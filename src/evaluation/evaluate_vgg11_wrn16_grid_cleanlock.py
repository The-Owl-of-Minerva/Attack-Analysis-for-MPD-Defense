"""
evaluate_vgg11_wrn16_grid.py
============================

Batch-resumable evaluation for:

    VGG11 / WRN16
        x no-AT / AT (or any labels supplied in the checkpoint manifest)
        x FGSM / PGD / BIM / CW
        x BPTT / BPTR / ASSG

For the four usual checkpoints this is 2 x 2 x 4 x 3 = 48 attack evaluations.

The script is deliberately manifest-driven.  If later you also want Vanilla
vs MPD-SGR as a second "method" dimension, simply add more checkpoint entries;
the attack code does not change.

Required local project files
----------------------------
    dataset.py
    models.py
    my_node.py
    snn_vgg_wrn.py
    snn_classic_attacks.py   <-- new file supplied together with this script

Key correctness choices
-----------------------
1. Test loader uses norm=False: images stay in raw [0,1] pixel space.
2. The returned dataset normalization module is inserted into the model.
   Therefore epsilon=8/255 and PGD/BIM alpha=0.01 are applied in true pixels.
3. Checkpoints load STRICTLY.  A wrong WRN width / dropout / architecture
   should fail instead of silently running with missing weights.
4. Linf bounds are asserted for FGSM / PGD / BIM.
5. C&W is reported as standard L2 C&W by default.  Its hyperparameters are
   recorded because the MPD-SGR paper does not fully specify them.
6. Partial CSV stores one completed batch per experiment/gradient/attack, so
   evaluation can resume after interruption.
7. CLEANLOCK computes one canonical clean prediction vector per checkpoint.
8. All attacks/gradients reuse that same clean vector and strict-ASR denominator.
9. batch_size is included in protocol_id to prevent unsafe resume mixing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.framework.dataset import get_loaders
from src.framework.models import get_model
from src.framework.my_node import MyBaseNode, MyIFNode, MyLIFNode, MyLIFNode2, PSNode

from src.attacks.snn_classic_attacks import (
    CWSingleResult,
    GradientConfig,
    assert_linf_bound,
    bim_linf_attack,
    configure_gradient,
    cw_l2_attack_single_c,
    fgsm_attack,
    forward_logits,
    merge_cw_results,
    perturbation_norms,
    pgd_linf_attack,
    set_sum_output,
    unwrap_model,
)


LOGGER = logging.getLogger("mpd_sgr_grid_eval")


# ---------------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Experiment / data.
    p.add_argument("--manifest", required=True, type=str,
                   help="JSON checkpoint manifest; see checkpoints.example.json")
    p.add_argument("--data_dir", default="./data", type=str)
    p.add_argument("--dataset", default="cifar10",
                   choices=["cifar10", "cifar100"])
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--worker", default=2, type=int)
    p.add_argument("--device_ids", default=[0], type=int, nargs="+")
    p.add_argument("--time_step", default=4, type=int)
    p.add_argument("--node_type", default="LIF",
                   choices=["LIF", "IF", "LIF2", "PSN"])
    p.add_argument("--encoder", default="dir", choices=["dir", "poi"])

    # These MUST match how the checkpoint was trained.
    p.add_argument("--vgg_dropout", default=0.0, type=float)
    p.add_argument("--wrn_widen_factor", default=4, type=int)
    p.add_argument("--wrn_dropout", default=0.0, type=float)

    # Attack grid.
    p.add_argument("--gradients", nargs="+",
                   default=["bptt", "bptr", "assg"],
                   choices=["bptt", "bptr", "assg"])
    p.add_argument("--attacks", nargs="+",
                   default=["fgsm", "pgd", "bim", "cw"],
                   choices=["fgsm", "pgd", "bim", "cw"])

    # MPD-SGR paper settings for FGSM/PGD/BIM.
    p.add_argument("--epsilon", default=8.0, type=float,
                   help="pixel-scale epsilon; 8 means 8/255")
    p.add_argument("--pgd_steps", default=7, type=int)
    p.add_argument("--bim_steps", default=7, type=int)
    p.add_argument("--iter_alpha", default=0.01, type=float,
                   help="PGD/BIM step size in raw [0,1] pixels")

    # Fixed BPTT surrogate.
    p.add_argument("--bptt_sg", default="triangle", type=str,
                   help="fixed BPTT surrogate; exact MPD-SGR TriangleGrad")
    p.add_argument("--bptt_alpha", default=1.0, type=float)

    # User's existing ASSG defaults.
    p.add_argument("--assg_sg", default="assg",
                   choices=["assg", "assg-t", "assg-r", "assg-s", "assg-g"],
                   help="use 'assg' to reproduce the prior ASSG code; "
                        "'assg-t' is an optional triangular-family ablation")
    p.add_argument("--assg_a", default=0.425, type=float)
    p.add_argument("--relax", default=1.5, type=float)
    p.add_argument("--beta_1", default=0.9, type=float)
    p.add_argument("--beta_2", default=0.9, type=float)

    # C&W.  Explicit because paper does not publish all these choices.
    p.add_argument("--cw_c_values", nargs="+", type=float,
                   default=[0.01, 0.1, 1.0, 10.0, 100.0],
                   help="grid of C&W c values; best successful L2 per sample wins")
    p.add_argument("--cw_steps", default=50, type=int)
    p.add_argument("--cw_lr", default=0.01, type=float)
    p.add_argument("--cw_kappa", default=0.0, type=float)
    p.add_argument("--cw_early_stop",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cw_linf_cap",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="NON-STANDARD sensitivity run: also cap C&W at epsilon")

    # Runtime / resumability.
    p.add_argument("--seed", default=2026, type=int)
    p.add_argument("--max_batches", default=-1, type=int,
                   help="-1 = entire test set; use 1 first for smoke test")
    p.add_argument("--resume_eval",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out_dir", default="./eval_vgg11_wrn16_grid", type=str)
    p.add_argument("--partial_csv", default="partial_batches.csv", type=str)
    p.add_argument("--summary_csv", default="summary.csv", type=str)
    p.add_argument("--summary_md", default="summary.md", type=str)
    p.add_argument("--log_file", default="evaluation.log", type=str)

    args = p.parse_args()

    if args.batch_size <= 0 or args.time_step <= 0:
        raise ValueError("batch_size and time_step must be positive")
    if args.pgd_steps <= 0 or args.bim_steps <= 0:
        raise ValueError("PGD/BIM steps must be positive")
    if args.epsilon < 0 or args.iter_alpha <= 0:
        raise ValueError("epsilon must be >=0 and iter_alpha >0")
    if any(c <= 0 for c in args.cw_c_values):
        raise ValueError("all C&W c values must be positive")

    return args


# ---------------------------------------------------------------------------
# Reproducibility and logging
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # CLEANLOCK: favor reproducibility over autotuned kernel selection.
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available() and hasattr(torch.backends, "cuda"):
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False


def configure_logging(out_dir: Path, log_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / log_name
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def stable_combo_seed(base_seed: int, *parts: str) -> int:
    """Stable seed independent of Python's randomized hash()."""
    payload = "|".join(parts).encode("utf-8")
    return int(base_seed) + int(zlib.crc32(payload) & 0x7FFFFFFF)


def protocol_id(args: argparse.Namespace) -> str:
    """
    Hash every setting that changes model construction or attack semantics.

    This prevents a dangerous resume bug: if you change epsilon, C&W c values,
    WRN width, ASSG parameters, etc. but reuse the same out_dir, old batch rows
    must NOT be silently treated as completed under the new protocol.
    """
    payload = {
        "dataset": args.dataset,
        # CLEANLOCK: batch_size changes batch_idx -> sample mapping.
        "batch_size": args.batch_size,
        "time_step": args.time_step,
        "node_type": args.node_type,
        "encoder": args.encoder,
        "vgg_dropout": args.vgg_dropout,
        "wrn_widen_factor": args.wrn_widen_factor,
        "wrn_dropout": args.wrn_dropout,
        "epsilon": args.epsilon,
        "pgd_steps": args.pgd_steps,
        "bim_steps": args.bim_steps,
        "iter_alpha": args.iter_alpha,
        "bptt_sg": args.bptt_sg,
        "bptt_alpha": args.bptt_alpha,
        "assg_sg": args.assg_sg,
        "assg_a": args.assg_a,
        "relax": args.relax,
        "beta_1": args.beta_1,
        "beta_2": args.beta_2,
        "cw_c_values": list(args.cw_c_values),
        "cw_steps": args.cw_steps,
        "cw_lr": args.cw_lr,
        "cw_kappa": args.cw_kappa,
        "cw_early_stop": args.cw_early_stop,
        "cw_linf_cap": args.cw_linf_cap,
        "seed": args.seed,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def get_device(args: argparse.Namespace) -> torch.device:
    if torch.cuda.is_available() and args.device_ids:
        return torch.device(f"cuda:{args.device_ids[0]}")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Experiment:
    name: str
    network: str
    training: str
    checkpoint: str
    method: str = "mpd_sgr"
    notes: str = ""


def load_manifest(path: str) -> List[Experiment]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = payload["experiments"] if isinstance(payload, dict) else payload

    if not isinstance(raw, list) or not raw:
        raise ValueError("Manifest must contain a non-empty 'experiments' list")

    experiments: List[Experiment] = []
    seen = set()

    for item in raw:
        exp = Experiment(
            name=str(item["name"]),
            network=str(item["network"]),
            training=str(item.get("training", "unknown")),
            checkpoint=str(item["checkpoint"]),
            method=str(item.get("method", "mpd_sgr")),
            notes=str(item.get("notes", "")),
        )

        if exp.name in seen:
            raise ValueError(f"Duplicate experiment name in manifest: {exp.name}")
        seen.add(exp.name)

        if exp.network not in {"VGG11", "WRN16"}:
            raise ValueError(
                f"{exp.name}: network must be VGG11 or WRN16, got {exp.network}"
            )

        experiments.append(exp)

    return experiments


# ---------------------------------------------------------------------------
# Dataset and model construction
# ---------------------------------------------------------------------------

def infer_num_classes(dataset: str) -> int:
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    raise ValueError(dataset)


def get_node_class(name: str):
    mapping = {
        "LIF": MyLIFNode,
        "IF": MyIFNode,
        "LIF2": MyLIFNode2,
        "PSN": PSNode,
    }
    return mapping[name]


def make_model_args(
    global_args: argparse.Namespace,
    network: str,
) -> SimpleNamespace:
    """
    Build exactly the attributes models.get_model() needs for VGG11 / WRN16.
    """
    return SimpleNamespace(
        network=network,
        time_step=global_args.time_step,
        num_classes=infer_num_classes(global_args.dataset),
        encoder=global_args.encoder,
        vgg_dropout=global_args.vgg_dropout,
        wrn_widen_factor=global_args.wrn_widen_factor,
        wrn_dropout=global_args.wrn_dropout,
    )


def _extract_state_dict(obj):
    """
    Accept common checkpoint formats but never silently ignore weight mismatch.
    """
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = obj.get(key)
            if isinstance(value, dict):
                return value

        # Pure state_dict case: dict[str, Tensor].
        if obj and all(isinstance(k, str) for k in obj.keys()):
            if any(torch.is_tensor(v) for v in obj.values()):
                return obj

    raise TypeError(
        "Could not find a model state_dict. Expected a pure state_dict or a "
        "checkpoint containing model_state_dict/state_dict/model."
    )


def _strip_prefix(state: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if state and all(k.startswith(prefix) for k in state):
        return {k[len(prefix):]: v for k, v in state.items()}
    return state


def load_state_dict_strict_flexible(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    """
    Strict checkpoint loading with controlled DataParallel prefix handling.

    We load into the *unwrapped* core model.  Only a leading 'module.' prefix
    may be removed automatically.  Architecture mismatches are fatal.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    state = _extract_state_dict(checkpoint)
    state = _strip_prefix(state, "module.")

    core = unwrap_model(model)
    try:
        core.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"\nSTRICT checkpoint load failed for {path}.\n"
            "This usually means network depth/width/dropout/class count differs "
            "from training.  In particular, verify --wrn_widen_factor.\n"
            f"Original error:\n{exc}"
        ) from exc


def build_model_for_experiment(
    args: argparse.Namespace,
    exp: Experiment,
    device: torch.device,
    dataset_normalization: Optional[nn.Module],
) -> nn.Module:
    """
    Build one VGG11 / WRN16 model for adversarial evaluation.

    Checkpoints were trained with normalization outside the model, so
    normalize.mean / normalize.std are not saved in weight_c.pth.

    Correct evaluation order:
        1. build the training-time model with normalization=None;
        2. strict-load checkpoint weights;
        3. attach dataset normalization after loading.

    This keeps strict architecture checking while allowing attacks in raw
    [0,1] pixel space with epsilon=8/255.
    """
    model_args = make_model_args(args, exp.network)
    node = get_node_class(args.node_type)

    model = get_model(
        model_args,
        device,
        node,
        normalization=None,
    )

    if torch.cuda.is_available() and args.device_ids:
        model = nn.DataParallel(model, device_ids=args.device_ids)
    else:
        model = nn.DataParallel(model)

    model.to(device)

    load_state_dict_strict_flexible(
        model,
        exp.checkpoint,
        device,
    )

    core = unwrap_model(model)
    if dataset_normalization is not None:
        core.normalize = dataset_normalization.to(device)
    else:
        core.normalize = None

    model.eval()
    set_sum_output(model, True)

    LOGGER.info(
        "Strict checkpoint load passed for %s; normalization attached after loading.",
        exp.name,
    )

    return model


# ---------------------------------------------------------------------------
# Clean predictions and batch metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model, x: torch.Tensor) -> torch.Tensor:
    """
    Prediction-only forward.

    ASSGrad keeps M_t / D_t adaptive tensors across attack forwards. With
    CIFAR-10 and batch_size=32, the last batch contains only 16 samples.
    Reusing ASSG during prediction can therefore mix retained [32,...] state
    with a [16,...] batch and trigger a shape mismatch.

    Prediction does not need a surrogate gradient. The hard spike forward is
    unchanged by the surrogate choice, so clean/adv classification is always
    evaluated with the fixed paper-aligned TriangleGrad (gamma=1.0).

    generate_adv() reconfigures BPTT / BPTR / ASSG immediately before attack
    gradient computation, so this does NOT weaken or alter the attack.
    """
    model.eval()
    set_sum_output(model, True)

    core = unwrap_model(model)
    core.set_backpropagation(
        "bptt",
        device=x.device,
        alpha=1.0,
        SG="triangle",
    )

    return forward_logits(model, x).argmax(dim=1)


def compute_batch_metrics(
    clean: torch.Tensor,
    adv: torch.Tensor,
    labels: torch.Tensor,
    clean_pred: torch.Tensor,
    adv_pred: torch.Tensor,
    elapsed_sec: float,
) -> Dict[str, float]:
    """
    Report both ordinary robust accuracy and strict ASR.

    strict_ASR = P(adv wrong | clean correct)
    This avoids counting samples the model already misclassified cleanly as
    successful adversarial attacks.
    """
    total = int(labels.numel())
    clean_correct_mask = clean_pred.eq(labels)
    adv_correct_mask = adv_pred.eq(labels)

    clean_correct = int(clean_correct_mask.sum().item())
    adv_correct = int(adv_correct_mask.sum().item())

    strict_success = int(
        (clean_correct_mask & adv_pred.ne(labels)).sum().item()
    )

    linf, l2 = perturbation_norms(clean, adv)

    return {
        "n": total,
        "clean_correct": clean_correct,
        "adv_correct": adv_correct,
        "strict_success": strict_success,
        "linf_sum": float(linf.sum().item()),
        "linf_max": float(linf.max().item()),
        "l2_sum": float(l2.sum().item()),
        "l2_max": float(l2.max().item()),
        "elapsed_sec": float(elapsed_sec),
    }


# ---------------------------------------------------------------------------
# Partial CSV resumability
# ---------------------------------------------------------------------------

PARTIAL_FIELDS = [
    "protocol_id",
    "experiment",
    "method",
    "network",
    "training",
    "checkpoint",
    "gradient",
    "attack",
    "batch_idx",
    "batch_size",
    "n",
    "clean_correct",
    "adv_correct",
    "strict_success",
    "linf_sum",
    "linf_max",
    "l2_sum",
    "l2_max",
    "elapsed_sec",
    "epsilon",
    "pgd_steps",
    "bim_steps",
    "iter_alpha",
    "bptt_sg",
    "bptt_alpha",
    "assg_sg",
    "assg_a",
    "relax",
    "beta_1",
    "beta_2",
    "cw_c_values",
    "cw_steps",
    "cw_lr",
    "cw_kappa",
    "cw_linf_cap",
]


def row_key(row: Dict[str, str]) -> Tuple[str, str, str, str, int]:
    return (
        row.get("protocol_id", ""),
        row["experiment"],
        row["gradient"],
        row["attack"],
        int(row["batch_idx"]),
    )


def read_completed_rows(path: Path) -> Tuple[List[Dict[str, str]], set]:
    if not path.exists():
        return [], set()

    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows, {row_key(r) for r in rows}


def append_partial_row(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PARTIAL_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in PARTIAL_FIELDS})
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# Attack execution
# ---------------------------------------------------------------------------

def make_gradient_cfg(
    args: argparse.Namespace,
    gradient: str,
) -> GradientConfig:
    return GradientConfig(
        mode=gradient,
        bptt_sg=args.bptt_sg,
        bptt_alpha=args.bptt_alpha,
        assg_sg=args.assg_sg,
        assg_a=args.assg_a,
        relax=args.relax,
        beta_1=args.beta_1,
        beta_2=args.beta_2,
    )


def run_cw_grid(
    model,
    clean: torch.Tensor,
    labels: torch.Tensor,
    *,
    cfg: GradientConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    """
    Independent C&W runs over c values.

    configure_gradient() is intentionally called before EACH c so ASSG's
    adaptive statistics start from the same initial state for every c trial.
    """
    results: List[CWSingleResult] = []

    linf_cap = (args.epsilon / 255.0) if args.cw_linf_cap else None

    for c in args.cw_c_values:
        configure_gradient(model, cfg, device)
        result = cw_l2_attack_single_c(
            model,
            clean,
            labels,
            c=float(c),
            kappa=args.cw_kappa,
            steps=args.cw_steps,
            lr=args.cw_lr,
            early_stop=args.cw_early_stop,
            linf_cap=linf_cap,
        )
        results.append(result)

    merged = merge_cw_results(clean, results)

    if linf_cap is not None:
        assert_linf_bound(clean, merged.adv, linf_cap)

    return merged.adv


def generate_adv(
    model,
    clean: torch.Tensor,
    labels: torch.Tensor,
    *,
    gradient: str,
    attack: str,
    args: argparse.Namespace,
    device: torch.device,
    combo_seed: int,
) -> torch.Tensor:
    cfg = make_gradient_cfg(args, gradient)
    eps = args.epsilon / 255.0

    if attack == "cw":
        return run_cw_grid(
            model,
            clean,
            labels,
            cfg=cfg,
            args=args,
            device=device,
        )

    # One independent trajectory -> initialize gradient estimator once.
    configure_gradient(model, cfg, device)

    if attack == "fgsm":
        return fgsm_attack(model, clean, labels, eps=eps)

    if attack == "pgd":
        # A generator gives deterministic random starts for this exact combo.
        # CUDA generator must be created on the same device type.
        if device.type == "cuda":
            generator = torch.Generator(device=device)
        else:
            generator = torch.Generator()
        generator.manual_seed(int(combo_seed))

        return pgd_linf_attack(
            model,
            clean,
            labels,
            eps=eps,
            alpha=args.iter_alpha,
            steps=args.pgd_steps,
            generator=generator,
        )

    if attack == "bim":
        return bim_linf_attack(
            model,
            clean,
            labels,
            eps=eps,
            alpha=args.iter_alpha,
            steps=args.bim_steps,
        )

    raise ValueError(attack)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def aggregate_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, str], Dict[str, object]] = {}

    for row in rows:
        key = (row["experiment"], row["gradient"], row["attack"])
        if key not in groups:
            groups[key] = {
                "experiment": row["experiment"],
                "method": row["method"],
                "network": row["network"],
                "training": row["training"],
                "checkpoint": row["checkpoint"],
                "gradient": row["gradient"],
                "attack": row["attack"],
                "n": 0,
                "clean_correct": 0,
                "adv_correct": 0,
                "strict_success": 0,
                "linf_sum": 0.0,
                "linf_max": 0.0,
                "l2_sum": 0.0,
                "l2_max": 0.0,
                "elapsed_sec": 0.0,
            }

        g = groups[key]
        g["n"] += int(row["n"])
        g["clean_correct"] += int(row["clean_correct"])
        g["adv_correct"] += int(row["adv_correct"])
        g["strict_success"] += int(row["strict_success"])
        g["linf_sum"] += float(row["linf_sum"])
        g["linf_max"] = max(float(g["linf_max"]), float(row["linf_max"]))
        g["l2_sum"] += float(row["l2_sum"])
        g["l2_max"] = max(float(g["l2_max"]), float(row["l2_max"]))
        g["elapsed_sec"] += float(row["elapsed_sec"])

    summary: List[Dict[str, object]] = []

    for g in groups.values():
        n = max(int(g["n"]), 1)
        clean_correct = int(g["clean_correct"])

        clean_acc = clean_correct / n
        robust_acc = int(g["adv_correct"]) / n
        asr = 1.0 - robust_acc
        strict_asr = (
            int(g["strict_success"]) / clean_correct
            if clean_correct > 0 else float("nan")
        )

        summary.append({
            **g,
            "clean_acc": clean_acc,
            "robust_acc": robust_acc,
            "asr": asr,
            "strict_asr": strict_asr,
            "linf_mean": float(g["linf_sum"]) / n,
            "l2_mean": float(g["l2_sum"]) / n,
        })

    summary.sort(
        key=lambda r: (
            str(r["network"]),
            str(r["training"]),
            str(r["experiment"]),
            str(r["gradient"]),
            str(r["attack"]),
        )
    )
    return summary


SUMMARY_FIELDS = [
    "experiment", "method", "network", "training", "gradient", "attack",
    "n", "clean_acc", "robust_acc", "asr", "strict_asr",
    "linf_mean", "linf_max", "l2_mean", "l2_max", "elapsed_sec",
    "checkpoint",
]


def write_summary_csv(path: Path, summary: Sequence[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in summary:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_FIELDS})


def fmt_pct(value) -> str:
    try:
        return f"{100.0 * float(value):.2f}"
    except Exception:
        return "nan"


def write_summary_md(path: Path, summary: Sequence[Dict[str, object]]) -> None:
    """
    Human-readable table.  Robust accuracy is the primary number to compare
    against the MPD-SGR paper.
    """
    lines = [
        "# VGG11 / WRN16 attack-grid summary",
        "",
        "| Experiment | Network | Train | Gradient | Attack | Clean Acc (%) | Robust Acc (%) | Strict ASR (%) | Linf max | L2 mean |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for row in summary:
        lines.append(
            "| {experiment} | {network} | {training} | {gradient} | {attack} | "
            "{clean} | {robust} | {strict} | {linf:.6f} | {l2:.6f} |".format(
                experiment=row["experiment"],
                network=row["network"],
                training=row["training"],
                gradient=str(row["gradient"]).upper(),
                attack=str(row["attack"]).upper(),
                clean=fmt_pct(row["clean_acc"]),
                robust=fmt_pct(row["robust_acc"]),
                strict=fmt_pct(row["strict_asr"]),
                linf=float(row["linf_max"]),
                l2=float(row["l2_mean"]),
            )
        )

    lines += [
        "",
        "Notes:",
        "- FGSM / PGD / BIM use Linf epsilon = 8/255 by default.",
        "- PGD / BIM default to 7 steps and alpha = 0.01.",
        "- CW is standard L2 C&W unless --cw_linf_cap is enabled.",
        "- Strict ASR is conditioned on samples that were clean-correct.",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLEANLOCK: one canonical clean baseline per checkpoint
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_canonical_clean_cache(
    model,
    test_loader,
    device: torch.device,
    max_batches: int,
    experiment_name: str,
):
    # Compute clean predictions exactly ONCE for one checkpoint.
    pred_cache = []
    label_cache = []
    total = 0
    correct = 0

    for batch_idx, (clean, labels) in enumerate(
        tqdm(
            test_loader,
            desc=f"{experiment_name}:CANONICAL_CLEAN",
            leave=False,
        )
    ):
        if max_batches >= 0 and batch_idx >= max_batches:
            break

        clean = clean.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        clean_pred = predict(model, clean)

        pred_cpu = clean_pred.detach().cpu().clone()
        labels_cpu = labels.detach().cpu().clone()

        pred_cache.append(pred_cpu)
        label_cache.append(labels_cpu)

        total += int(labels_cpu.numel())
        correct += int(pred_cpu.eq(labels_cpu).sum().item())

    if total <= 0:
        raise RuntimeError(
            f"CLEANLOCK: canonical clean pass produced no samples for "
            f"{experiment_name}."
        )

    return pred_cache, label_cache, total, correct


def append_clean_baseline_audit(
    path: Path,
    *,
    exp,
    n: int,
    clean_correct: int,
    batch_size: int,
) -> None:
    fields = [
        "experiment",
        "method",
        "network",
        "training",
        "checkpoint",
        "batch_size",
        "n",
        "clean_correct",
        "clean_acc",
    ]
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "experiment": exp.name,
            "method": exp.method,
            "network": exp.network,
            "training": exp.training,
            "checkpoint": exp.checkpoint,
            "batch_size": batch_size,
            "n": n,
            "clean_correct": clean_correct,
            "clean_acc": clean_correct / max(n, 1),
        })
        f.flush()
        os.fsync(f.fileno())


def assert_summary_clean_consistency(
    summary: Sequence[Dict[str, object]],
) -> None:
    # Hard fail if the same checkpoint has different clean baselines.
    groups: Dict[Tuple[str, str], set] = {}

    for row in summary:
        key = (str(row["experiment"]), str(row["checkpoint"]))
        signature = (
            int(row["n"]),
            round(float(row["clean_acc"]), 15),
        )
        groups.setdefault(key, set()).add(signature)

    bad = {key: values for key, values in groups.items() if len(values) != 1}
    if bad:
        details = "\n".join(
            f"  {key}: {sorted(values)}"
            for key, values in bad.items()
        )
        raise RuntimeError(
            "CLEANLOCK consistency assertion FAILED. The same checkpoint "
            "has different (n, clean_acc) values across attack/gradient rows:\n"
            + details
        )

    LOGGER.info(
        "CLEANLOCK assertion passed: every checkpoint has exactly one "
        "clean baseline across all attack/gradient rows."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    configure_logging(out_dir, args.log_file)
    seed_everything(args.seed)

    device = get_device(args)
    experiments = load_manifest(args.manifest)
    current_protocol_id = protocol_id(args)

    LOGGER.info("Device: %s", device)
    LOGGER.info("Protocol ID: %s", current_protocol_id)
    LOGGER.info("Experiments: %d", len(experiments))
    LOGGER.info("Gradients: %s", args.gradients)
    LOGGER.info("Attacks: %s", args.attacks)
    LOGGER.info(
        "Primary Linf protocol: epsilon=%s/255, PGD steps=%d, BIM steps=%d, alpha=%.6f",
        args.epsilon, args.pgd_steps, args.bim_steps, args.iter_alpha,
    )
    LOGGER.info(
        "C&W protocol: c=%s, steps=%d, lr=%g, kappa=%g, linf_cap=%s",
        args.cw_c_values, args.cw_steps, args.cw_lr, args.cw_kappa, args.cw_linf_cap,
    )

    # IMPORTANT: norm=False keeps x in [0,1], and normalization is put inside
    # the model so pixel-space epsilon has the correct meaning.
    _, test_loader, dataset_normalization = get_loaders(
        args.data_dir,
        args.batch_size,
        dataset=args.dataset,
        worker=args.worker,
        norm=False,
    )
    if dataset_normalization is not None:
        dataset_normalization = dataset_normalization.to(device)

    partial_path = out_dir / args.partial_csv
    summary_csv_path = out_dir / args.summary_csv
    summary_md_path = out_dir / args.summary_md

    prior_rows, completed_all = read_completed_rows(partial_path)
    completed = {
        key for key in completed_all
        if key[0] == current_protocol_id
    }

    if partial_path.exists() and args.resume_eval:
        foreign = len(completed_all) - len(completed)
        if foreign:
            LOGGER.warning(
                "Partial CSV contains %d rows from a different protocol ID; "
                "they will NOT be reused for this run.",
                foreign,
            )

    if not args.resume_eval and partial_path.exists():
        LOGGER.info("resume_eval=False: removing old partial CSV %s", partial_path)
        partial_path.unlink()
        prior_rows, completed = [], set()

    LOGGER.info("Previously completed batch records: %d", len(completed))

    for exp in experiments:
        LOGGER.info("=" * 80)
        LOGGER.info(
            "Loading %s | network=%s | training=%s | method=%s",
            exp.name, exp.network, exp.training, exp.method,
        )
        LOGGER.info("Checkpoint: %s", exp.checkpoint)

        model = build_model_for_experiment(
            args,
            exp,
            device,
            dataset_normalization,
        )

        # CLEANLOCK: one and only one clean evaluation for this checkpoint.
        (
            canonical_clean_pred_cache,
            canonical_label_cache,
            canonical_n,
            canonical_clean_correct,
        ) = build_canonical_clean_cache(
            model,
            test_loader,
            device,
            args.max_batches,
            exp.name,
        )

        canonical_clean_acc = (
            canonical_clean_correct / max(canonical_n, 1)
        )

        LOGGER.info(
            "CLEANLOCK baseline | %s | n=%d clean_correct=%d clean_acc=%.6f%% "
            "batch_size=%d",
            exp.name,
            canonical_n,
            canonical_clean_correct,
            100.0 * canonical_clean_acc,
            args.batch_size,
        )

        append_clean_baseline_audit(
            out_dir / "clean_baseline.csv",
            exp=exp,
            n=canonical_n,
            clean_correct=canonical_clean_correct,
            batch_size=args.batch_size,
        )

        for gradient in args.gradients:
            for attack in args.attacks:
                LOGGER.info("-" * 70)
                LOGGER.info(
                    "Start combination: %s | %s | %s",
                    exp.name, gradient.upper(), attack.upper(),
                )

                combo_base_seed = stable_combo_seed(
                    args.seed, exp.name, gradient, attack
                )

                for batch_idx, (clean, labels) in enumerate(
                    tqdm(
                        test_loader,
                        desc=f"{exp.name}:{gradient}:{attack}",
                        leave=False,
                    )
                ):
                    if args.max_batches >= 0 and batch_idx >= args.max_batches:
                        break

                    key = (current_protocol_id, exp.name, gradient, attack, batch_idx)
                    if key in completed:
                        continue

                    clean = clean.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)

                    # CLEANLOCK: reuse the single canonical clean prediction.
                    if batch_idx >= len(canonical_clean_pred_cache):
                        raise RuntimeError(
                            f"CLEANLOCK cache missing batch {batch_idx} "
                            f"for {exp.name}."
                        )

                    cached_labels = canonical_label_cache[batch_idx]
                    current_labels_cpu = labels.detach().cpu()

                    if not torch.equal(current_labels_cpu, cached_labels):
                        raise RuntimeError(
                            f"CLEANLOCK DataLoader order mismatch at "
                            f"{exp.name} batch={batch_idx}. "
                            "Refusing to compute an invalid strict ASR."
                        )

                    clean_pred = canonical_clean_pred_cache[batch_idx].to(
                        device, non_blocking=True
                    )

                    batch_seed = int(combo_base_seed + batch_idx)
                    seed_everything(batch_seed)

                    start = time.perf_counter()
                    adv = generate_adv(
                        model,
                        clean,
                        labels,
                        gradient=gradient,
                        attack=attack,
                        args=args,
                        device=device,
                        combo_seed=batch_seed,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - start

                    adv_pred = predict(model, adv)

                    metrics = compute_batch_metrics(
                        clean,
                        adv,
                        labels,
                        clean_pred,
                        adv_pred,
                        elapsed,
                    )

                    row = {
                        "protocol_id": current_protocol_id,
                        "experiment": exp.name,
                        "method": exp.method,
                        "network": exp.network,
                        "training": exp.training,
                        "checkpoint": exp.checkpoint,
                        "gradient": gradient,
                        "attack": attack,
                        "batch_idx": batch_idx,
                        "batch_size": args.batch_size,
                        **metrics,
                        "epsilon": args.epsilon,
                        "pgd_steps": args.pgd_steps,
                        "bim_steps": args.bim_steps,
                        "iter_alpha": args.iter_alpha,
                        "bptt_sg": args.bptt_sg,
                        "bptt_alpha": args.bptt_alpha,
                        "assg_sg": args.assg_sg,
                        "assg_a": args.assg_a,
                        "relax": args.relax,
                        "beta_1": args.beta_1,
                        "beta_2": args.beta_2,
                        "cw_c_values": ";".join(str(v) for v in args.cw_c_values),
                        "cw_steps": args.cw_steps,
                        "cw_lr": args.cw_lr,
                        "cw_kappa": args.cw_kappa,
                        "cw_linf_cap": args.cw_linf_cap,
                    }

                    append_partial_row(partial_path, row)
                    completed.add(key)

                    LOGGER.info(
                        "%s %s %s batch=%d n=%d clean=%.2f%% robust=%.2f%% "
                        "strict_success=%d Linf_max=%.6f time=%.2fs",
                        exp.name,
                        gradient.upper(),
                        attack.upper(),
                        batch_idx,
                        metrics["n"],
                        100.0 * metrics["clean_correct"] / max(metrics["n"], 1),
                        100.0 * metrics["adv_correct"] / max(metrics["n"], 1),
                        metrics["strict_success"],
                        metrics["linf_max"],
                        elapsed,
                    )

        # Release one architecture/checkpoint before loading the next.
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Re-read disk so summary includes both old resumed rows and new rows.
    all_rows, _ = read_completed_rows(partial_path)
    current_rows = [
        row for row in all_rows
        if row.get("protocol_id", "") == current_protocol_id
    ]
    summary = aggregate_rows(current_rows)

    # CLEANLOCK: do not save a formal table unless clean baseline is identical.
    assert_summary_clean_consistency(summary)

    write_summary_csv(summary_csv_path, summary)
    write_summary_md(summary_md_path, summary)

    LOGGER.info("=" * 80)
    LOGGER.info("Finished. Partial batches: %s", partial_path)
    LOGGER.info("Summary CSV: %s", summary_csv_path)
    LOGGER.info("Summary Markdown: %s", summary_md_path)


if __name__ == "__main__":
    main()
