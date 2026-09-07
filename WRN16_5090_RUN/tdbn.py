"""Threshold-dependent batch normalization used by MPD-SGR.

The implementation follows the functional form from Zheng et al. (2021):
    y = lambda * alpha * V_th * (x - mean) / sqrt(var + eps) + beta

It is implemented as BatchNorm2d whose affine weight is initialized to
``alpha * V_th``. Inputs are flattened as [T*B, C, H, W], so the statistics
are computed jointly over time, batch, and spatial dimensions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ThresholdDependentBatchNorm2d(nn.BatchNorm2d):
    def __init__(
        self,
        num_features: int,
        *,
        alpha: float,
        v_th: float,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        if not affine:
            raise ValueError("tdBN requires affine=True")
        if alpha <= 0 or v_th <= 0:
            raise ValueError("tdBN alpha and v_th must be positive")
        self.tdbn_alpha = float(alpha)
        self.v_th = float(v_th)
        super().__init__(
            num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        super().reset_parameters()
        if self.affine:
            nn.init.constant_(self.weight, self.tdbn_alpha * self.v_th)
            nn.init.zeros_(self.bias)

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return f"{base}, tdbn_alpha={self.tdbn_alpha}, v_th={self.v_th}"
