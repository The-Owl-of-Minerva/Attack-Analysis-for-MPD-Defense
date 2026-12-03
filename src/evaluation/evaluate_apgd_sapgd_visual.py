"""
evaluate_apgd_sapgd_visual.py

APGD / SA-PGD white-box evaluation + perturbation visualization for
the existing VGG11 / WRN16 SNN MPD-SGR experiment folder.

Expected project files in the same folder:
    attack.py
    dataset.py
    models.py
    my_node.py
    snn_vgg_wrn.py
    tdbn.py
    utils.py
    configs/checkpoints.json

Outputs:
    <out_dir>/summary.csv
    <out_dir>/summary.md
    <out_dir>/visuals/<experiment>/sample_XXXX.png

Visualization layout (one PNG per selected sample):
    APGD  : Original | Perturbation (display-scaled) | Adversarial
    SA-PGD: Original | Perturbation (display-scaled) | Adversarial

Notes:
- Attack inputs stay in raw [0,1] pixel space.
- Dataset normalization is attached INSIDE the model only after strict
  checkpoint loading, matching the previous VGG11/WRN16 evaluator protocol.
- Default epsilon=8 means 8/255.
- Perturbation images are display-scaled:
      delta_vis = delta / (2*eps) + 0.5
  so zero perturbation appears mid-gray and +/-eps maps toward 0/1.
  This scaling is only for display; actual attack tensors are unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.attacks.attack import My_APGD, SAPGD
from src.framework.dataset import get_loaders
from src.framework.models import get_model
from src.framework.my_node import MyBaseNode, MyIFNode, MyLIFNode, MyLIFNode2, PSNode


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@dataclass
class Experiment:
    name: str
    network: str
    checkpoint: str
    training: str = ""
    method: str = ""


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--manifest", default="./configs/checkpoints.json")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--worker", default=2, type=int)
    p.add_argument("--device_ids", default=[0], type=int, nargs="+")
    p.add_argument("--time_step", default=4, type=int)
    p.add_argument("--node_type", default="LIF", choices=["LIF", "IF", "LIF2", "PSN"])
    p.add_argument("--encoder", default="dir", choices=["dir", "poi"])

    # Must match the trained architecture.
    p.add_argument("--v_threshold", default=1.0, type=float)
    p.add_argument("--tau", default=1.0, type=float)
    p.add_argument("--sg_gamma", default=1.0, type=float)
    p.add_argument("--tdbn_alpha", default=1.0, type=float)
    p.add_argument("--vgg_dropout", default=0.0, type=float)
    p.add_argument("--wrn_widen_factor", default=4, type=int)
    p.add_argument("--wrn_dropout", default=0.0, type=float)

    # Attacks.
    p.add_argument("--attacks", nargs="+", default=["apgd", "sapgd"],
                   choices=["apgd", "sapgd"])
    p.add_argument("--epsilon", default=8.0, type=float,
                   help="pixel-scale epsilon; 8 means 8/255")
    p.add_argument("--steps", default=100, type=int)
    p.add_argument("--restarts", default=1, type=int)
    p.add_argument("--loss", default="ce", choices=["ce", "dlr"])

    # Fixed surrogate settings used by the original package for these attacks.
    p.add_argument("--apgd_atan_alpha", default=12.0, type=float)
    p.add_argument("--sapgd_atan_alpha", default=16.0, type=float)

    # Runtime / output.
    p.add_argument("--seed", default=2026, type=int)
    p.add_argument("--max_batches", default=-1, type=int,
                   help="-1 = entire test set; use 1 for a smoke test")
    p.add_argument("--visual_samples", default=5, type=int,
                   help="number of test samples visualized per experiment")
    p.add_argument("--out_dir", default="./results/results_apgd_sapgd_visual")

    args = p.parse_args()
    if args.batch_size <= 0 or args.steps <= 0:
        raise ValueError("batch_size and steps must be positive")
    if args.epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    return args


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(args):
    if torch.cuda.is_available() and args.device_ids:
        return torch.device(f"cuda:{args.device_ids[0]}")
    args.device_ids = []
    return torch.device("cpu")


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def set_sum_output(model, flag=True):
    core = unwrap(model)
    if hasattr(core, "sum_output"):
        core.sum_output = bool(flag)


def reset_snn_state(model):
    for module in model.modules():
        if isinstance(module, MyBaseNode):
            module.n_reset()


def logits_from_output(out: torch.Tensor):
    if out.dim() == 3:
        return out.mean(dim=1)
    if out.dim() != 2:
        raise RuntimeError(f"Expected [B,C] or [B,T,C], got {tuple(out.shape)}")
    return out


def forward_logits(model, x):
    return logits_from_output(model(x))


def infer_num_classes(dataset):
    if dataset == "cifar10":
        return 10
    if dataset == "cifar100":
        return 100
    raise ValueError(dataset)


def node_class(name):
    return {
        "LIF": MyLIFNode,
        "IF": MyIFNode,
        "LIF2": MyLIFNode2,
        "PSN": PSNode,
    }[name]


def read_manifest(path: str) -> List[Experiment]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    items = payload["experiments"] if isinstance(payload, dict) else payload
    exps = []
    for item in items:
        network = str(item["network"])
        if network not in {"VGG11", "WRN16"}:
            continue
        exps.append(
            Experiment(
                name=str(item["name"]),
                network=network,
                checkpoint=str(item["checkpoint"]),
                training=str(item.get("training", "")),
                method=str(item.get("method", "")),
            )
        )
    if not exps:
        raise RuntimeError("No VGG11/WRN16 experiments found in manifest.")
    return exps


def model_args(args, network):
    return SimpleNamespace(
        network=network,
        time_step=args.time_step,
        num_classes=infer_num_classes(args.dataset),
        encoder=args.encoder,
        v_threshold=args.v_threshold,
        tau=args.tau,
        sg_gamma=args.sg_gamma,
        tdbn_alpha=args.tdbn_alpha,
        vgg_dropout=args.vgg_dropout,
        wrn_widen_factor=args.wrn_widen_factor,
        wrn_dropout=args.wrn_dropout,
    )


def extract_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = obj.get(key)
            if isinstance(value, dict):
                return value
        if obj and all(isinstance(k, str) for k in obj.keys()):
            if any(torch.is_tensor(v) for v in obj.values()):
                return obj
    raise TypeError("Cannot find model state_dict in checkpoint.")


def strip_module_prefix(state):
    if state and all(k.startswith("module.") for k in state):
        return {k[len("module."):]: v for k, v in state.items()}
    return state


def load_strict(model, checkpoint_path, device):
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(p)
    try:
        ckpt = torch.load(p, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(p, map_location=device)
    state = strip_module_prefix(extract_state_dict(ckpt))
    unwrap(model).load_state_dict(state, strict=True)


def build_model(args, exp, device, dataset_normalization):
    # Reproduce training-time structure first.
    m = get_model(
        model_args(args, exp.network),
        device,
        node_class(args.node_type),
        normalization=None,
    )
    if torch.cuda.is_available() and args.device_ids:
        m = nn.DataParallel(m, device_ids=args.device_ids)
    else:
        m = nn.DataParallel(m)
    m.to(device)

    # Strict checkpoint load BEFORE attaching normalization.
    load_strict(m, exp.checkpoint, device)

    core = unwrap(m)
    core.normalize = (
        dataset_normalization.to(device)
        if dataset_normalization is not None else None
    )
    m.eval()
    set_sum_output(m, True)
    return m


def configure_eval_gradient(model, device):
    """
    Prediction does not need an attack surrogate.
    Use the fixed paper-aligned triangular SG to avoid carrying adaptive state
    from one attack into clean/adv prediction.
    """
    unwrap(model).set_backpropagation(
        "bptt", device=device, alpha=1.0, SG="triangle"
    )


@torch.no_grad()
def predict(model, x, device):
    reset_snn_state(model)
    configure_eval_gradient(model, device)
    set_sum_output(model, True)
    return forward_logits(model, x).argmax(1)


def make_attack(model, attack_name, args, device):
    eps = args.epsilon / 255.0
    core = unwrap(model)
    set_sum_output(model, True)

    if attack_name == "apgd":
        core.set_backpropagation(
            "bptt", device=device, alpha=args.apgd_atan_alpha, SG="atan"
        )
        return My_APGD(
            model,
            norm="Linf",
            eps=eps,
            steps=args.steps,
            n_restarts=args.restarts,
            seed=args.seed,
            loss=args.loss,
            eot_iter=1,
            verbose=False,
            range=(0.0, 1.0),
        )

    if attack_name == "sapgd":
        core.set_backpropagation(
            "bptt", device=device, alpha=args.sapgd_atan_alpha, SG="atan"
        )
        return SAPGD(
            model,
            norm="Linf",
            eps=eps,
            steps=args.steps,
            n_restarts=args.restarts,
            seed=args.seed,
            loss=args.loss,
            eot_iter=1,
            verbose=False,
            range=(0.0, 1.0),
        )

    raise ValueError(attack_name)


def perturbation_stats(x, x_adv):
    d = (x_adv - x).detach()
    flat = d.flatten(1)
    linf = flat.abs().max(1).values
    l2 = flat.norm(p=2, dim=1)
    return linf, l2


def tensor_to_img(x):
    return x.detach().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)


def perturb_to_img(delta, eps):
    if eps <= 0:
        return np.full(
            (delta.shape[1], delta.shape[2], delta.shape[0]),
            0.5,
            dtype=np.float32,
        )
    z = (delta.detach().cpu() / (2.0 * eps) + 0.5).clamp(0.0, 1.0)
    return z.permute(1, 2, 0).numpy()


def class_name(idx, dataset):
    if dataset == "cifar10" and 0 <= int(idx) < 10:
        return CIFAR10_CLASSES[int(idx)]
    return str(int(idx))


def save_visual(
    out_path: Path,
    x,
    y,
    clean_pred,
    adv_by_attack: Dict[str, torch.Tensor],
    adv_pred_by_attack: Dict[str, int],
    eps,
    dataset,
):
    attacks = [k for k in ("apgd", "sapgd") if k in adv_by_attack]
    if not attacks:
        return

    fig, axes = plt.subplots(len(attacks), 3, figsize=(10, 3.5 * len(attacks)))
    if len(attacks) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, name in enumerate(attacks):
        x_adv = adv_by_attack[name]
        delta = x_adv - x
        linf = float(delta.abs().max().item())

        axes[r, 0].imshow(tensor_to_img(x))
        axes[r, 0].set_title(
            f"Original\ntrue={class_name(y, dataset)}, "
            f"pred={class_name(clean_pred, dataset)}"
        )

        axes[r, 1].imshow(perturb_to_img(delta, eps))
        axes[r, 1].set_title(
            f"{name.upper()} perturbation\n"
            f"display-scaled, Linf={linf:.5f}"
        )

        axes[r, 2].imshow(tensor_to_img(x_adv))
        axes[r, 2].set_title(
            f"{name.upper()} adversarial\n"
            f"pred={class_name(adv_pred_by_attack[name], dataset)}"
        )

        for c in range(3):
            axes[r, c].axis("off")

    fig.suptitle(f"epsilon = {eps:.6f} ({eps * 255:.2f}/255)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_summary(rows: List[Dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    md_path = out_dir / "summary.md"

    fields = [
        "experiment", "network", "training", "method", "attack",
        "epsilon", "steps", "restarts",
        "clean_acc", "robust_acc", "strict_asr", "legacy_asr",
        "linf_max", "linf_mean", "l2_mean",
        "n", "clean_correct", "strict_success", "runtime_sec",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = [
        "| Experiment | Attack | Clean Acc | Robust Acc | Strict ASR | "
        "L∞ max | L2 mean | n | Runtime(s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['attack']} | "
            f"{100*r['clean_acc']:.2f}% | {100*r['robust_acc']:.2f}% | "
            f"{100*r['strict_asr']:.2f}% | {r['linf_max']:.6f} | "
            f"{r['l2_mean']:.6f} | {r['n']} | {r['runtime_sec']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args)
    out_dir = Path(args.out_dir)
    eps = args.epsilon / 255.0

    print(f"[INFO] device = {device}")
    print(f"[INFO] epsilon = {args.epsilon}/255 = {eps:.8f}")
    print(f"[INFO] attacks = {args.attacks}")

    exps = read_manifest(args.manifest)

    # Raw [0,1] image tensors; normalization is inserted into the model.
    _, test_loader, dataset_normalization = get_loaders(
        args.data_dir,
        args.batch_size,
        dataset=args.dataset,
        worker=args.worker,
        norm=False,
    )

    final_rows = []

    for exp in exps:
        print("=" * 80)
        print(f"[EXPERIMENT] {exp.name} | {exp.network} | {exp.checkpoint}")
        model = build_model(args, exp, device, dataset_normalization)

        agg = {
            name: {
                "n": 0,
                "clean_correct": 0,
                "adv_correct": 0,
                "strict_success": 0,
                "linf_sum": 0.0,
                "linf_max": 0.0,
                "l2_sum": 0.0,
                "runtime": 0.0,
            }
            for name in args.attacks
        }

        visual_done = 0
        total_batches = len(test_loader)
        if args.max_batches >= 0:
            total_batches = min(total_batches, args.max_batches)

        iterator = iter(test_loader)
        for batch_idx in tqdm(range(total_batches), desc=exp.name):
            x, y = next(iterator)
            x, y = x.to(device), y.to(device)

            clean_pred = predict(model, x, device)
            clean_mask = clean_pred.eq(y)

            batch_adv = {}
            batch_adv_pred = {}

            for attack_name in args.attacks:
                # Re-create gradient state for every independent trajectory.
                reset_snn_state(model)
                attack = make_attack(model, attack_name, args, device)

                start = time.perf_counter()
                x_adv = attack(x, y).detach()
                elapsed = time.perf_counter() - start

                if x_adv.shape != x.shape:
                    raise RuntimeError(
                        f"{attack_name}: shape mismatch {x_adv.shape} vs {x.shape}"
                    )

                # Explicit attack-space checks.
                if float(x_adv.min().item()) < -1e-6 or float(x_adv.max().item()) > 1.0 + 1e-6:
                    raise RuntimeError(f"{attack_name}: adversarial image left [0,1].")

                linf, l2 = perturbation_stats(x, x_adv)
                if float(linf.max().item()) > eps + 2e-6:
                    raise RuntimeError(
                        f"{attack_name}: Linf bound violated: "
                        f"{float(linf.max().item()):.8f} > {eps:.8f}"
                    )

                adv_pred = predict(model, x_adv, device)
                adv_mask = adv_pred.eq(y)
                strict_success = clean_mask & (~adv_mask)

                a = agg[attack_name]
                b = int(y.numel())
                a["n"] += b
                a["clean_correct"] += int(clean_mask.sum().item())
                a["adv_correct"] += int(adv_mask.sum().item())
                a["strict_success"] += int(strict_success.sum().item())
                a["linf_sum"] += float(linf.sum().item())
                a["linf_max"] = max(a["linf_max"], float(linf.max().item()))
                a["l2_sum"] += float(l2.sum().item())
                a["runtime"] += elapsed

                batch_adv[attack_name] = x_adv
                batch_adv_pred[attack_name] = adv_pred

            # Save matched APGD/SA-PGD views for the same source samples.
            can_visual = min(
                x.size(0),
                max(args.visual_samples - visual_done, 0),
            )
            for j in range(can_visual):
                adv_one = {k: v[j] for k, v in batch_adv.items()}
                pred_one = {k: int(v[j].item()) for k, v in batch_adv_pred.items()}
                save_visual(
                    out_dir / "visuals" / exp.name / f"sample_{visual_done:04d}.png",
                    x[j],
                    int(y[j].item()),
                    int(clean_pred[j].item()),
                    adv_one,
                    pred_one,
                    eps,
                    args.dataset,
                )
                visual_done += 1

        for attack_name, a in agg.items():
            n = max(a["n"], 1)
            cc = a["clean_correct"]
            robust_acc = a["adv_correct"] / n
            clean_acc = cc / n
            strict_asr = a["strict_success"] / max(cc, 1)
            row = {
                "experiment": exp.name,
                "network": exp.network,
                "training": exp.training,
                "method": exp.method,
                "attack": "APGD" if attack_name == "apgd" else "SA-PGD",
                "epsilon": args.epsilon,
                "steps": args.steps,
                "restarts": args.restarts,
                "clean_acc": clean_acc,
                "robust_acc": robust_acc,
                "strict_asr": strict_asr,
                "legacy_asr": 1.0 - robust_acc,
                "linf_max": a["linf_max"],
                "linf_mean": a["linf_sum"] / n,
                "l2_mean": a["l2_sum"] / n,
                "n": a["n"],
                "clean_correct": cc,
                "strict_success": a["strict_success"],
                "runtime_sec": a["runtime"],
            }
            final_rows.append(row)

            print(
                f"[RESULT] {exp.name} {row['attack']}: "
                f"clean={100*clean_acc:.2f}% "
                f"robust={100*robust_acc:.2f}% "
                f"strict_ASR={100*strict_asr:.2f}% "
                f"Linf_max={a['linf_max']:.6f}"
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    csv_path, md_path = save_summary(final_rows, out_dir)
    print(f"[DONE] CSV: {csv_path}")
    print(f"[DONE] Markdown: {md_path}")
    print(f"[DONE] Visuals: {out_dir / 'visuals'}")


if __name__ == "__main__":
    main()
