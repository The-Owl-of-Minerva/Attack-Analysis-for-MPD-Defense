"""Exact MPD-SGR recording and regularization utilities.

For each layer l, timestep t and channel c:
    Omega_c^l(t) = Phi((mu_c^l(t)+gamma)/sigma_c^l(t))
                 - Phi((mu_c^l(t)-gamma)/sigma_c^l(t))

The final loss is the mean over every retained (l,t,c) value. The final linear
classifier is naturally excluded because it is not a MyBaseNode.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.framework.my_node import MyBaseNode


def reset_snn_state(model):
    for module in model.modules():
        if isinstance(module, MyBaseNode):
            module.n_reset()


def set_mem_recording(model, flag=True):
    for module in model.modules():
        if isinstance(module, MyBaseNode):
            module.requires_mem = bool(flag)
            if flag:
                module.mem_collect = []


def clear_mem_recording(model):
    for module in model.modules():
        if isinstance(module, MyBaseNode):
            module.mem_collect = []


def normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def get_mem_tensor_from_node(node) -> Optional[torch.Tensor]:
    mem = getattr(node, "mem_collect", None)
    if mem is None:
        return None
    if isinstance(mem, list):
        valid = [x for x in mem if torch.is_tensor(x)]
        if not valid:
            return None
        mem = torch.stack(valid, dim=0)
    if not torch.is_tensor(mem) or mem.numel() == 0:
        return None
    return mem


def gaussian_overlap_tensor(centered_mem, gamma=1.0, eps=1e-6):
    """Return Omega without reducing the retained timestep/channel dimensions."""
    if centered_mem.dim() == 5:       # [T,B,C,H,W]
        reduce_dims = (1, 3, 4)
    elif centered_mem.dim() == 3:     # [T,B,C]
        reduce_dims = (1,)
    else:
        raise ValueError(f"Unsupported membrane shape: {tuple(centered_mem.shape)}")
    mu = centered_mem.mean(dim=reduce_dims)
    sigma = centered_mem.std(dim=reduce_dims, unbiased=False).clamp_min(eps)
    return normal_cdf((mu + gamma) / sigma) - normal_cdf((mu - gamma) / sigma)


def empirical_overlap(centered_mem, gamma=1.0):
    return (centered_mem.abs() <= gamma).float().mean()


def collect_mpd_sgr_loss(model, gamma=1.0, skip_last=False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    named_nodes = [(name, m) for name, m in model.named_modules() if isinstance(m, MyBaseNode)]
    candidates = named_nodes[:-1] if skip_last and len(named_nodes) > 1 else named_nodes
    log: Dict[str, Any] = {
        "mpd_sgr_total_nodes": len(named_nodes),
        "mpd_sgr_candidate_layers": len(candidates),
    }
    all_omega: List[torch.Tensor] = []
    valid_layers = 0

    for idx, (name, node) in enumerate(candidates):
        prefix = f"layer_{idx:02d}"
        log[f"{prefix}_name"] = name
        mem = get_mem_tensor_from_node(node)
        if mem is None:
            log[f"{prefix}_status"] = "no_valid_mem"
            continue
        try:
            threshold = torch.as_tensor(node.get_thres(), device=mem.device, dtype=mem.dtype)
            centered = mem - threshold
            omega_tc = gaussian_overlap_tensor(centered, gamma=gamma)
        except (RuntimeError, TypeError, ValueError) as exc:
            log[f"{prefix}_status"] = f"calculation_failed:{type(exc).__name__}"
            continue

        all_omega.append(omega_tc.reshape(-1))
        valid_layers += 1
        with torch.no_grad():
            log[f"{prefix}_status"] = "valid"
            log[f"{prefix}_mem_shape"] = tuple(mem.shape)
            log[f"{prefix}_omega_gauss"] = float(omega_tc.mean().detach().cpu())
            log[f"{prefix}_omega_emp"] = float(empirical_overlap(centered.detach(), gamma).cpu())
            log[f"{prefix}_mu"] = float(centered.detach().mean().cpu())
            log[f"{prefix}_std"] = float(centered.detach().std(unbiased=False).cpu())
            log[f"{prefix}_terms"] = int(omega_tc.numel())

    log["mpd_sgr_valid_layers"] = valid_layers
    if not all_omega:
        try:
            zero = next(model.parameters()).sum() * 0.0
        except StopIteration:
            zero = torch.tensor(0.0)
        log["mpd_sgr_terms"] = 0
        log["mpd_sgr_loss"] = 0.0
        return zero, log

    flat = torch.cat(all_omega, dim=0)
    loss = flat.mean()
    log["mpd_sgr_terms"] = int(flat.numel())
    log["mpd_sgr_loss"] = float(loss.detach().cpu())
    return loss, log


def forward_with_mpd_sgr(model, x, gamma=1.0, skip_last=False):
    reset_snn_state(model)
    set_mem_recording(model, True)
    try:
        output = model(x)
        mpd_loss, log = collect_mpd_sgr_loss(model, gamma=gamma, skip_last=skip_last)
    finally:
        set_mem_recording(model, False)
    return output, mpd_loss, log
