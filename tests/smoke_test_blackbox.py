# -*- coding: utf-8 -*-
"""Smoke test for the integrated external attacks.

Uses a tiny differentiable CNN as a stand-in for the SNN (returns [B, C]
logits, mimicking sum_output=True).  Verifies each attack actually runs and
produces adversarial examples on CUDA/CPU.  Small query budgets for speed.

Run from the repo root:
    python -m tests.smoke_test_blackbox
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attacks.snn_blackbox_attacks import (  # noqa: E402
    square_attack,
    sparse_rs_attack,
    autoattack_attack,
    load_meta_model,
)
from src.attacks.snn_classic_attacks import GradientConfig  # noqa: E402


class TinyCNN(nn.Module):
    """Stand-in model: raw [0,1] NCHW -> [B,10] logits (like an SNN head)."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, n_classes)
        self.sum_output = True  # mimic SNN attribute used by set_sum_output

    def forward(self, x):
        h = self.features(x).flatten(1)
        return self.fc(h)


def train_proxy(model, device, steps=400, n=256):
    """Quickly train the proxy on a synthetic separable task so clean acc is
    high -- attacks only perturb correctly-classified samples, so this is
    needed to observe real attack effect."""
    torch.manual_seed(1)
    # class-conditional Gaussian blobs -> easily separable
    centers = torch.randn(10, 3, 1, 1, device=device) * 2.0
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(steps):
        y = torch.randint(0, 10, (n,), device=device)
        x = (centers[y] + 0.3 * torch.randn(n, 3, 32, 32, device=device)).clamp(0, 1)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return centers


def make_batch(device, centers, n=16):
    torch.manual_seed(2)
    y = torch.randint(0, 10, (n,), device=device)
    x = (centers[y] + 0.3 * torch.randn(n, 3, 32, 32, device=device)).clamp(0, 1)
    return x, y


def report(name, model, x, y, adv):
    with torch.no_grad():
        clean_pred = model(x).argmax(1)
        adv_pred = model(adv).argmax(1)
    clean_acc = (clean_pred == y).float().mean().item()
    adv_acc = (adv_pred == y).float().mean().item()
    linf = (adv - x).abs().amax().item()
    shape_ok = adv.shape == x.shape and torch.isfinite(adv).all()
    # PASS = runs cleanly AND (perturbs images OR drops accuracy)
    effective = (linf > 1e-6) or (adv_acc < clean_acc)
    ok = shape_ok and effective
    print(f"[{name}] shape_ok={shape_ok} clean_acc={clean_acc:.2f} "
          f"adv_acc={adv_acc:.2f} linf_max={linf:.4f} effective={effective}")
    return ok


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    model = TinyCNN().to(device)
    centers = train_proxy(model, device)
    x, y = make_batch(device, centers)
    with torch.no_grad():
        print("proxy clean acc:", (model(x).argmax(1) == y).float().mean().item())
    results = {}

    # 1. Square (gradient-free)
    try:
        adv = square_attack(model, x, y, norm="Linf", eps=8 / 255,
                            n_queries=1500, p_init=0.8, seed=0, device=device)
        results["square"] = report("square", model, x, y, adv)
    except Exception as e:
        results["square"] = False
        print("[square] FAILED:", repr(e))

    # 2. Sparse-RS (gradient-free, L0)
    try:
        adv = sparse_rs_attack(model, x, y, norm="L0", eps=150,
                               n_queries=1500, p_init=0.3, seed=0, device=device)
        results["sparse-rs"] = report("sparse-rs", model, x, y, adv)
    except Exception as e:
        results["sparse-rs"] = False
        print("[sparse-rs] FAILED:", repr(e))

    # 3. AutoAttack blackbox (Square only)
    try:
        adv = autoattack_attack(model, x, y, mode="blackbox", norm="Linf",
                                eps=8 / 255, seed=0, n_queries=1500, device=device)
        results["autoattack-blackbox"] = report("autoattack-blackbox", model, x, y, adv)
    except Exception as e:
        results["autoattack-blackbox"] = False
        print("[autoattack-blackbox] FAILED:", repr(e))

    # 4. AutoAttack gradient (full ensemble through differentiable stand-in)
    try:
        adv = autoattack_attack(model, x, y, mode="gradient", norm="Linf",
                                eps=8 / 255, seed=0, device=device)
        results["autoattack-gradient"] = report("autoattack-gradient", model, x, y, adv)
    except Exception as e:
        results["autoattack-gradient"] = False
        print("[autoattack-gradient] FAILED:", repr(e))

    # 5. MetaAttack meta-model load + forward (full attack needs real SNN tuning)
    try:
        ckpt = Path(__file__).resolve().parent.parent / "ckpt" / "metaattack" / "0.7234403cifar_VGG.pt"
        if ckpt.exists():
            meta = load_meta_model(str(ckpt), device)
            with torch.no_grad():
                out = meta(x)
            ok = out.shape == x.shape and torch.isfinite(out).all()
            results["metaattack-load"] = ok
            print(f"[metaattack-load] meta_forward_ok={ok} out_shape={tuple(out.shape)}")
        else:
            results["metaattack-load"] = None
            print("[metaattack-load] SKIPPED (checkpoint not copied yet):", ckpt)
    except Exception as e:
        results["metaattack-load"] = False
        print("[metaattack-load] FAILED:", repr(e))

    print("\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else ('SKIP' if v is None else 'FAIL')}")
    core = [results.get(k) for k in
            ["square", "sparse-rs", "autoattack-blackbox", "autoattack-gradient"]]
    print("CORE ATTACKS:", "ALL PASS" if all(core) else "ISSUES")


if __name__ == "__main__":
    main()
