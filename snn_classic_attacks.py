"""
snn_classic_attacks.py
======================

Classic white-box attacks for SNNs with a *separate* gradient-estimator switch.

This module intentionally does NOT hide BPTT / BPTR / ASSG inside each attack
class.  The evaluation script first configures the SNN backward rule, then runs
the same FGSM / PGD / BIM / C&W optimizer.  This makes the comparison

    attack optimizer  x  gradient estimator

explicit and auditable.

Expected project API
--------------------
The model (or model.module under DataParallel) must expose

    set_backpropagation(mode, device, alpha, relax, beta_1, beta_2, SG)

as implemented by the project's VGG11SNN / WRN16SNN.

Notes
-----
1. Inputs handled here are raw image tensors in [0, 1].  Dataset normalization
   should therefore live *inside the model*, as in the project's evaluation
   scripts using get_loaders(..., norm=False).

2. BPTT uses the uploaded project's exact MPD-SGR TriangleGrad (gamma=1) by default.

3. "ASSG" defaults to the same ASSG variant used in the user's existing
   attack.py / README: SG="assg" (adaptive Atan surrogate).  For an additional
   same-family triangular ablation, set assg_sg="assg-t".

4. FGSM / PGD / BIM are Linf attacks.  C&W below is the standard untargeted L2
   optimization attack.  The MPD-SGR paper states a standard C&W objective but
   does not publish all C&W hyperparameters; therefore C&W c, steps, lr, kappa
   are explicit experiment parameters rather than hidden constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model / gradient helpers
# ---------------------------------------------------------------------------

def unwrap_model(model):
    """Return the underlying module when model is wrapped by DataParallel."""
    return model.module if hasattr(model, "module") else model


def set_sum_output(model, flag: bool = True) -> None:
    """
    Force SNN output to [B, C] when the model exposes `sum_output`.

    The attacks use cross entropy on one logit vector per sample.  The project
    models average logits across the T time steps when sum_output=True.
    """
    core = unwrap_model(model)
    if hasattr(core, "sum_output"):
        core.sum_output = bool(flag)


def logits_from_output(output: torch.Tensor) -> torch.Tensor:
    """Convert [B,T,C] output to [B,C] if a model still returns time logits."""
    if output.dim() == 3:
        return output.mean(dim=1)
    if output.dim() != 2:
        raise RuntimeError(f"Expected logits [B,C] or [B,T,C], got {tuple(output.shape)}")
    return output


def forward_logits(model, x: torch.Tensor) -> torch.Tensor:
    """Single model forward returning [B,C] logits."""
    return logits_from_output(model(x))


@dataclass(frozen=True)
class GradientConfig:
    """
    Configuration of the SNN backward approximation.

    bptt_sg / bptt_alpha:
        Fixed surrogate used for ordinary BPTT.  The project calls QGateGrad
        "qgate"; its backward is the finite-support triangular surrogate.

    assg_sg:
        "assg"   -> user's existing ASSG / adaptive Atan implementation.
        "assg-t" -> adaptive triangular ASSG (optional matched-family ablation).
    """

    mode: str
    bptt_sg: str = "triangle"
    bptt_alpha: float = 1.0
    assg_sg: str = "assg"
    assg_a: float = 0.425
    relax: float = 1.5
    beta_1: float = 0.9
    beta_2: float = 0.9


def configure_gradient(model, cfg: GradientConfig, device: torch.device) -> None:
    """
    Replace the neuron backward rule for ONE independent attack trajectory.

    Call this once before FGSM/PGD/BIM, and once before every independent C&W
    c-value run.  Re-creating the ASSG modules also resets their M_t / D_t
    statistics, so unrelated batches or C&W c trials do not contaminate one
    another.
    """
    core = unwrap_model(model)
    if not hasattr(core, "set_backpropagation"):
        raise AttributeError(
            "Model does not expose set_backpropagation(); "
            "use the project-compatible VGG11SNN / WRN16SNN."
        )

    mode = cfg.mode.lower()

    if mode == "bptt":
        core.set_backpropagation(
            "bptt",
            device,
            alpha=cfg.bptt_alpha,
            relax=cfg.relax,
            beta_1=cfg.beta_1,
            beta_2=cfg.beta_2,
            SG=cfg.bptt_sg,
        )
    elif mode == "bptr":
        # MyLIFNode / MyIFNode dispatch to the custom BPTR autograd function
        # whenever module.mode == "bptr".  The surrogate object is then not
        # used for the BPTR spike backward itself, but keeping qgate here makes
        # the model state explicit and reproducible.
        core.set_backpropagation(
            "bptr",
            device,
            alpha=cfg.bptt_alpha,
            relax=cfg.relax,
            beta_1=cfg.beta_1,
            beta_2=cfg.beta_2,
            SG=cfg.bptt_sg,
        )
    elif mode == "assg":
        # ASSG is still BPTT through time; what changes is the spike surrogate.
        core.set_backpropagation(
            "bptt",
            device,
            alpha=cfg.assg_a,
            relax=cfg.relax,
            beta_1=cfg.beta_1,
            beta_2=cfg.beta_2,
            SG=cfg.assg_sg,
        )
    else:
        raise ValueError(f"Unknown gradient mode {cfg.mode!r}; use bptt/bptr/assg.")


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _validate_images(images: torch.Tensor) -> None:
    if images.dim() != 4:
        raise ValueError(f"Expected image tensor [B,C,H,W], got {tuple(images.shape)}")
    # Do not synchronize GPU here just to assert the range on every iteration.
    # The evaluator uses norm=False loaders, so the contract is [0,1].


def _ce_input_gradient(model, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    d CE(model(x), y) / d x without accumulating model-parameter gradients.
    """
    x = x.detach().requires_grad_(True)
    logits = forward_logits(model, x)
    loss = F.cross_entropy(logits, labels, reduction="sum")
    (grad,) = torch.autograd.grad(
        loss,
        x,
        retain_graph=False,
        create_graph=False,
        only_inputs=True,
    )
    return grad.detach()


def perturbation_norms(
    clean: torch.Tensor,
    adv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample (Linf, L2) norms in raw [0,1] pixel space."""
    delta = (adv - clean).detach().flatten(1)
    linf = delta.abs().amax(dim=1)
    l2 = delta.pow(2).sum(dim=1).sqrt()
    return linf, l2


def assert_linf_bound(
    clean: torch.Tensor,
    adv: torch.Tensor,
    eps: float,
    atol: float = 1e-6,
) -> None:
    """Fail loudly if a supposedly Linf-bounded attack violates epsilon."""
    linf, _ = perturbation_norms(clean, adv)
    worst = float(linf.max().item())
    if worst > float(eps) + float(atol):
        raise AssertionError(
            f"Linf constraint violated: max ||delta||_inf={worst:.8f} "
            f"> eps={eps:.8f} (+ atol={atol})"
        )


# ---------------------------------------------------------------------------
# FGSM / PGD / BIM
# ---------------------------------------------------------------------------

def fgsm_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Untargeted FGSM in raw pixel space."""
    _validate_images(images)
    x = images.detach()
    grad = _ce_input_gradient(model, x, labels)
    adv = (x + float(eps) * grad.sign()).clamp(0.0, 1.0).detach()
    assert_linf_bound(x, adv, eps)
    return adv


def pgd_linf_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    eps: float,
    alpha: float,
    steps: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Untargeted Linf PGD.

    MPD-SGR paper protocol:
        eps   = 8/255
        steps = 7
        alpha = 0.01

    PGD differs from BIM here only by its random start.
    """
    _validate_images(images)
    if steps <= 0:
        raise ValueError("PGD steps must be positive")
    if eps < 0 or alpha <= 0:
        raise ValueError("PGD requires eps >= 0 and alpha > 0")

    clean = images.detach()

    # Uniform random start within [-eps, eps].
    noise = torch.empty_like(clean)
    if generator is None:
        noise.uniform_(-float(eps), float(eps))
    else:
        noise.uniform_(-float(eps), float(eps), generator=generator)

    adv = (clean + noise).clamp(0.0, 1.0).detach()

    for _ in range(int(steps)):
        grad = _ce_input_gradient(model, adv, labels)
        adv = adv + float(alpha) * grad.sign()

        # Projection to the Linf ball around the *original* clean image.
        delta = torch.clamp(adv - clean, min=-float(eps), max=float(eps))
        adv = (clean + delta).clamp(0.0, 1.0).detach()

    assert_linf_bound(clean, adv, eps)
    return adv


def bim_linf_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    eps: float,
    alpha: float,
    steps: int,
) -> torch.Tensor:
    """
    Untargeted BIM / iterative FGSM.

    Same sign-gradient update and Linf projection as PGD, but starts exactly
    from the clean image (no random start).
    """
    _validate_images(images)
    if steps <= 0:
        raise ValueError("BIM steps must be positive")
    if eps < 0 or alpha <= 0:
        raise ValueError("BIM requires eps >= 0 and alpha > 0")

    clean = images.detach()
    adv = clean.clone()

    for _ in range(int(steps)):
        grad = _ce_input_gradient(model, adv, labels)
        adv = adv + float(alpha) * grad.sign()
        delta = torch.clamp(adv - clean, min=-float(eps), max=float(eps))
        adv = (clean + delta).clamp(0.0, 1.0).detach()

    assert_linf_bound(clean, adv, eps)
    return adv


# ---------------------------------------------------------------------------
# C&W L2
# ---------------------------------------------------------------------------

def _to_tanh_space(images: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Stable inverse of x = (tanh(w)+1)/2.

    Clamping avoids atanh(+-1) for exact black/white pixels.
    """
    x = images.clamp(eps, 1.0 - eps)
    z = x * 2.0 - 1.0
    return torch.atanh(z)


def _cw_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    kappa: float,
) -> torch.Tensor:
    """
    Standard untargeted C&W margin term.

    real  = logit of true class
    other = largest non-true logit

    Minimization seeks other >= real + kappa.
    For kappa=0 this becomes max(real-other, 0).
    """
    if logits.dim() != 2:
        raise ValueError(f"C&W expects [B,C] logits, got {tuple(logits.shape)}")

    real = logits.gather(1, labels[:, None]).squeeze(1)

    mask = F.one_hot(labels, num_classes=logits.shape[1]).bool()
    other = logits.masked_fill(mask, float("-inf")).amax(dim=1)

    return torch.clamp(real - other + float(kappa), min=0.0)


@dataclass
class CWSingleResult:
    """Result of one fixed-c C&W optimization run."""
    adv: torch.Tensor
    best_l2_sq: torch.Tensor
    success: torch.Tensor


def cw_l2_attack_single_c(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    c: float,
    kappa: float = 0.0,
    steps: int = 50,
    lr: float = 0.01,
    early_stop: bool = True,
    early_stop_interval: Optional[int] = None,
    linf_cap: Optional[float] = None,
) -> CWSingleResult:
    """
    Standard untargeted C&W L2 attack for ONE fixed value of c.

    Objective (per sample):
        ||x_adv - x||_2^2 + c * f(x_adv)

    where f encourages a non-true logit to exceed the true-class logit.

    Why one c at a time?
    --------------------
    The MPD-SGR paper does not specify C&W's c.  The evaluator therefore runs
    an explicit c grid and selects, per sample, the successful candidate with
    minimum L2 distortion.  Crucially, it can reinitialize ASSG before each c
    trial, so independent c searches do not share adaptive surrogate moments.

    linf_cap
    --------
    None -> classic C&W L2 (recommended primary result).
    float -> additionally clamp each candidate into an Linf ball.  This is NOT
             standard C&W; use only as a sensitivity analysis for the paper's
             ambiguous "epsilon=8/255 for all attacks" table caption.
    """
    _validate_images(images)
    if c <= 0:
        raise ValueError("C&W c must be positive")
    if steps <= 0 or lr <= 0:
        raise ValueError("C&W steps and lr must be positive")
    if kappa < 0:
        raise ValueError("C&W kappa must be nonnegative")

    clean = images.detach()
    w = _to_tanh_space(clean).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([w], lr=float(lr))

    batch = clean.shape[0]
    best_l2_sq = torch.full(
        (batch,), float("inf"), device=clean.device, dtype=clean.dtype
    )
    best_adv = clean.clone()
    best_success = torch.zeros(batch, device=clean.device, dtype=torch.bool)

    if early_stop_interval is None:
        early_stop_interval = max(int(steps) // 10, 1)

    previous_cost = float("inf")

    for step in range(int(steps)):
        adv = 0.5 * (torch.tanh(w) + 1.0)

        if linf_cap is not None:
            # Optional non-standard sensitivity variant.
            delta = torch.clamp(
                adv - clean,
                min=-float(linf_cap),
                max=float(linf_cap),
            )
            adv = (clean + delta).clamp(0.0, 1.0)

        logits = forward_logits(model, adv)
        l2_sq = (adv - clean).flatten(1).pow(2).sum(dim=1)
        margin = _cw_margin_loss(logits, labels, kappa=kappa)
        per_sample_cost = l2_sq + float(c) * margin
        cost = per_sample_cost.sum()

        optimizer.zero_grad(set_to_none=True)

        # Only differentiate w.  This avoids accumulating useless gradients in
        # model parameters during attack generation.
        (grad_w,) = torch.autograd.grad(
            cost,
            w,
            retain_graph=False,
            create_graph=False,
            only_inputs=True,
        )
        w.grad = grad_w
        optimizer.step()

        with torch.no_grad():
            pred = logits.argmax(dim=1)
            success = pred.ne(labels)
            improved = success & (l2_sq < best_l2_sq)

            best_l2_sq = torch.where(improved, l2_sq, best_l2_sq)
            if improved.any():
                best_adv[improved] = adv.detach()[improved]
            best_success |= success

            # Match the common torchattacks-style early-stop idea, but expose it
            # as a parameter rather than silently fixing behavior.
            if early_stop and (step + 1) % int(early_stop_interval) == 0:
                current_cost = float(cost.detach().item())
                if current_cost > previous_cost:
                    break
                previous_cost = current_cost

    return CWSingleResult(
        adv=best_adv.detach(),
        best_l2_sq=best_l2_sq.detach(),
        success=torch.isfinite(best_l2_sq).detach(),
    )


def merge_cw_results(
    clean: torch.Tensor,
    results: Sequence[CWSingleResult],
) -> CWSingleResult:
    """
    Select the smallest-L2 successful C&W adversarial example per sample.
    """
    if not results:
        raise ValueError("Need at least one C&W result to merge")

    batch = clean.shape[0]
    best_l2_sq = torch.full(
        (batch,), float("inf"), device=clean.device, dtype=clean.dtype
    )
    best_adv = clean.detach().clone()

    for result in results:
        if result.adv.shape != clean.shape:
            raise ValueError("C&W result shape mismatch")
        improved = result.success & (result.best_l2_sq < best_l2_sq)
        best_l2_sq = torch.where(improved, result.best_l2_sq, best_l2_sq)
        if improved.any():
            best_adv[improved] = result.adv[improved]

    success = torch.isfinite(best_l2_sq)
    return CWSingleResult(
        adv=best_adv.detach(),
        best_l2_sq=best_l2_sq.detach(),
        success=success.detach(),
    )
