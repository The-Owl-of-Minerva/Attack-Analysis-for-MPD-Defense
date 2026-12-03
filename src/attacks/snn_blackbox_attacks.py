"""
snn_blackbox_attacks.py
=======================

Unified adapter that wires four external attacks into the SNN evaluation
framework.  SNNs produce non-differentiable spike outputs, so the attacks here
query the model through *forward passes only* (score-based / black-box), except
AutoAttack's gradient-based components which can optionally reuse the project's
ASSG / BPTT / BPTR surrogate gradient.

Vendored sources (see third_party/<name>/LICENSE):
    - Square Attack   : autoattack.square.SquareAttack   (pure query-based)
    - Sparse-RS       : sparse_rs.RSAttack               (pure query-based, L0/patch/frame)
    - AutoAttack      : autoattack.AutoAttack            (ensemble: APGD/FAB gradient + Square query)
    - MetaAttack      : metaattack.cw_black.BlackBoxL2   (meta-model guided, needs pretrained meta ckpt)

Important facts (do not mislabel these as all gradient-free):
    * Square / Sparse-RS are genuinely gradient-free.
    * AutoAttack is an ENSEMBLE.  Only its Square component is gradient-free;
      APGD-CE/APGD-DLR/FAB need gradients.  Use mode="blackbox" to run Square
      only, or mode="gradient" to run the full ensemble through the SNN surrogate.
    * MetaAttack is a learned-gradient black-box attack: the target SNN is only
      queried forward, but attack directions come from a pretrained meta-model
      (trained on ANN gradients).  A meta checkpoint is REQUIRED.

Input convention
----------------
All functions take raw images in [0, 1], NCHW, matching the project's
norm=False loaders (normalization lives inside the SNN model).  The SNN forward
is wrapped to return [B, C] continuous scores (mean over time steps), which is
what score-based attacks need -- not binary spikes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .snn_classic_attacks import (
    forward_logits,
    logits_from_output,
    set_sum_output,
    unwrap_model,
)


# ---------------------------------------------------------------------------
# SNN forward wrapper
# ---------------------------------------------------------------------------

class SNNLogitsModel:
    """Callable returning [B, C] logits from a (possibly DataParallel) SNN.

    Forces sum_output=True so the model averages logits across time steps, and
    runs under no_grad for pure query-based attacks.  For AutoAttack's gradient
    components the same callable is used WITHOUT no_grad (see make_predict).
    """

    def __init__(self, model, *, no_grad: bool = True):
        self.model = model
        self.no_grad = no_grad
        set_sum_output(model, True)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.no_grad:
            with torch.no_grad():
                out = self.model(x)
        else:
            out = self.model(x)
        return logits_from_output(out)


def make_predict(model, *, no_grad: bool = True):
    """Return a fresh-logits callable for query-based attacks.

    Sparse-RS mutates returned logits in place, so each call must yield a fresh
    float tensor -- logits_from_output already returns a new tensor.
    """
    return SNNLogitsModel(model, no_grad=no_grad)


# ---------------------------------------------------------------------------
# Square Attack (gradient-free)
# ---------------------------------------------------------------------------

def square_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    norm: str = "Linf",
    eps: float = 8.0 / 255.0,
    n_queries: int = 5000,
    p_init: float = 0.8,
    n_restarts: int = 1,
    seed: int = 0,
    targeted: bool = False,
    loss: str = "margin",
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> torch.Tensor:
    """Square Attack via the vendored torch implementation (query-only)."""
    from .third_party.autoattack.square import SquareAttack

    device = device or images.device
    predict = make_predict(model, no_grad=True)
    atk = SquareAttack(
        predict,
        norm=norm,
        eps=eps,
        n_queries=n_queries,
        p_init=p_init,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        targeted=targeted,
        loss=loss,
        device=device,
    )
    adv = atk.perturb(images, labels)
    return adv.detach()


# ---------------------------------------------------------------------------
# Sparse-RS (gradient-free, sparse threat models)
# ---------------------------------------------------------------------------

def sparse_rs_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    norm: str = "L0",
    eps: int = 150,
    n_queries: int = 10000,
    p_init: float = 0.3,
    n_restarts: int = 1,
    seed: int = 0,
    targeted: bool = False,
    loss: str = "margin",
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> torch.Tensor:
    """Sparse-RS attack.  norm in {L0, patches, frames}.

    eps meaning: L0 -> number of pixels; patches -> patch area; frames -> border
    width.  This is a SPARSE threat model, not Linf/L2.
    """
    from .third_party.sparse_rs import RSAttack

    device = device or images.device
    predict = make_predict(model, no_grad=True)
    atk = RSAttack(
        predict,
        norm=norm,
        n_queries=n_queries,
        eps=eps,
        p_init=p_init,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        targeted=targeted,
        loss=loss,
        device=device,
    )
    _, adv = atk.perturb(images, labels)
    return adv.detach()


# ---------------------------------------------------------------------------
# AutoAttack (ensemble; blackbox = Square only, gradient = full ensemble)
# ---------------------------------------------------------------------------

def autoattack_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    mode: str = "blackbox",
    norm: str = "Linf",
    eps: float = 8.0 / 255.0,
    seed: int = 0,
    n_queries: int = 5000,
    device: Optional[torch.device] = None,
    verbose: bool = False,
    gradient_cfg=None,
) -> torch.Tensor:
    """AutoAttack ensemble.

    mode="blackbox": run ONLY the gradient-free Square component (safe for SNN).
    mode="gradient": run the full standard ensemble (apgd-ce, apgd-t, fab-t,
        square).  The gradient components differentiate through the SNN's
        surrogate gradient; configure it beforehand via gradient_cfg
        (a GradientConfig) so APGD/FAB use BPTT/BPTR/ASSG.
    """
    from .third_party.autoattack.autoattack import AutoAttack

    device = device or images.device

    if mode == "gradient":
        if gradient_cfg is not None:
            from .snn_classic_attacks import configure_gradient
            configure_gradient(model, gradient_cfg, device)
        predict = make_predict(model, no_grad=False)
        attacks_to_run = []  # version='standard'
        version = "standard"
    elif mode == "blackbox":
        predict = make_predict(model, no_grad=True)
        attacks_to_run = ["square"]
        version = "custom"
    else:
        raise ValueError(f"Unknown AutoAttack mode {mode!r}; use blackbox/gradient.")

    # PyTorch mode (is_tf_model=False): AutoAttack calls model(x) on torch
    # tensors and expects torch logits.  Pass the SNN callable directly.
    aa = AutoAttack(
        predict,
        norm=norm,
        eps=eps,
        seed=seed,
        verbose=verbose,
        attacks_to_run=attacks_to_run,
        version=version,
        device=str(device),
    )
    adv = aa.run_standard_evaluation(
        images.to(device), labels.to(device), bs=images.shape[0]
    )
    return adv.detach()


# ---------------------------------------------------------------------------
# MetaAttack (meta-model guided black-box; requires pretrained meta checkpoint)
# ---------------------------------------------------------------------------

def load_meta_model(meta_checkpoint: str, device: torch.device):
    """Load the pretrained MetaAttack meta-model (conv encoder-decoder).

    The shipped checkpoint was trained on ANN (VGG) gradients; attack directions
    may transfer imperfectly to SNN decision boundaries.  See docs for the
    ANN-surrogate retraining route.
    """
    from .third_party.metaattack.learner import Learner

    config = [
        ('conv2d', [32, 3, 3, 3, 1, 1]), ('relu', [True]), ('bn', [32]),
        ('conv2d', [64, 32, 4, 4, 2, 1]), ('relu', [True]), ('bn', [64]),
        ('conv2d', [128, 64, 4, 4, 2, 1]), ('relu', [True]), ('bn', [128]),
        ('conv2d', [256, 128, 4, 4, 2, 1]), ('relu', [True]), ('bn', [256]),
        ('convt2d', [256, 128, 4, 4, 2, 1]), ('relu', [True]), ('bn', [128]),
        ('convt2d', [128, 64, 4, 4, 2, 1]), ('relu', [True]), ('bn', [64]),
        ('convt2d', [64, 32, 4, 4, 2, 1]), ('relu', [True]), ('bn', [32]),
        ('convt2d', [32, 3, 3, 3, 1, 1]),
    ]
    meta = Learner(config, 3, 32)
    state = torch.load(meta_checkpoint, map_location=device)
    if isinstance(state, dict) and "net" in state and isinstance(state["net"], dict):
        state = state["net"]
    # The shipped checkpoint stores the Meta wrapper's state_dict, whose keys
    # are prefixed with "net." (e.g. net.vars.0).  Strip it to match Learner.
    if isinstance(state, dict) and any(k.startswith("net.") for k in state):
        state = {k[len("net."):]: v for k, v in state.items() if k.startswith("net.")}
    meta.load_state_dict(state)
    meta.eval()
    return meta.to(device)


def metaattack_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    meta_checkpoint: str,
    device: Optional[torch.device] = None,
    targeted: bool = False,
    max_steps: int = 1000,
    search_steps: int = 5,
    learning_rate: float = 1e-2,
    update_pixels: int = 250,
    finetune_interval: int = 3,
) -> torch.Tensor:
    """MetaAttack black-box L2 attack on the SNN (forward-only target queries).

    Processes one image at a time (the vendored attack is batch-1).  Requires a
    pretrained meta-model checkpoint.  Returns adversarial images in [0, 1].
    """
    from .third_party.metaattack.cw_black import BlackBoxL2

    device = device or images.device
    if not Path(meta_checkpoint).exists():
        raise FileNotFoundError(
            f"MetaAttack meta-model checkpoint not found: {meta_checkpoint}. "
            "MetaAttack requires a pretrained meta-model; see docs/ATTACKS.md."
        )

    meta_model = load_meta_model(meta_checkpoint, device)
    predict = make_predict(model, no_grad=True)

    attacker = BlackBoxL2(
        targeted=targeted,
        search_steps=search_steps,
        max_steps=max_steps,
        cuda=(device.type == "cuda"),
        learning_rate=learning_rate,
        update_pixels=update_pixels,
        finetune_interval=finetune_interval,
    )

    adv_batch = images.detach().clone()
    for i in range(images.shape[0]):
        x_i = images[i:i + 1].to(device)
        y_i = labels[i:i + 1].to(device)
        # vendored run() returns numpy NHWC best attack
        best_adv, _, _, _ = attacker.run(predict, meta_model, x_i, y_i, batch_idx=i)
        adv_np = np.asarray(best_adv[0], dtype=np.float32)  # HWC
        adv_t = torch.from_numpy(adv_np).permute(2, 0, 1).unsqueeze(0).to(device)
        adv_batch[i:i + 1] = adv_t.clamp(0.0, 1.0)
    return adv_batch.detach()


# ---------------------------------------------------------------------------
# Registry / dispatch
# ---------------------------------------------------------------------------

# Attacks that need NO gradient estimator (run once, gradient label = "none").
GRADIENT_FREE_ATTACKS = {"square", "sparse-rs", "autoattack-blackbox", "metaattack"}

# Attacks that CAN use the SNN surrogate gradient.
GRADIENT_ATTACKS = {"autoattack-gradient"}


def run_blackbox_attack(
    attack: str,
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    args=None,
    device: Optional[torch.device] = None,
    combo_seed: int = 0,
    gradient_cfg=None,
) -> torch.Tensor:
    """Dispatch a black-box / external attack by name.

    `args` is an argparse Namespace carrying the evaluator's hyperparameters
    (epsilon, bb_* fields).  Sensible defaults are used when fields are absent.
    """
    device = device or images.device

    def g(name, default):
        return getattr(args, name, default) if args is not None else default

    eps = g("epsilon", 8.0) / 255.0

    if attack == "square":
        return square_attack(
            model, images, labels,
            norm=g("bb_square_norm", "Linf"),
            eps=eps,
            n_queries=g("bb_n_queries", 5000),
            p_init=g("bb_square_p", 0.8),
            seed=combo_seed,
            device=device,
        )

    if attack == "sparse-rs":
        return sparse_rs_attack(
            model, images, labels,
            norm=g("bb_sparse_norm", "L0"),
            eps=g("bb_sparse_eps", 150),
            n_queries=g("bb_n_queries", 10000),
            p_init=g("bb_sparse_p", 0.3),
            seed=combo_seed,
            device=device,
        )

    if attack == "autoattack-blackbox":
        return autoattack_attack(
            model, images, labels,
            mode="blackbox",
            norm=g("bb_square_norm", "Linf"),
            eps=eps,
            seed=combo_seed,
            n_queries=g("bb_n_queries", 5000),
            device=device,
        )

    if attack == "autoattack-gradient":
        return autoattack_attack(
            model, images, labels,
            mode="gradient",
            norm=g("bb_square_norm", "Linf"),
            eps=eps,
            seed=combo_seed,
            device=device,
            gradient_cfg=gradient_cfg,
        )

    if attack == "metaattack":
        return metaattack_attack(
            model, images, labels,
            meta_checkpoint=g("bb_meta_checkpoint", ""),
            device=device,
            max_steps=g("bb_meta_steps", 1000),
            search_steps=g("bb_meta_search", 5),
        )

    raise ValueError(f"Unknown external attack {attack!r}")
