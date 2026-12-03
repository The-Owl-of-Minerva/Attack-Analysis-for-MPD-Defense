"""Paper-aligned VGG11 and WRN16 SNN backbones for CIFAR.

Architecture alignment:
- VGG11 follows the VGG11 layout used by the SNN-RAT reference code:
  8 convolutional layers, three AvgPool operations, and a
  8192 -> 4096 -> 4096 -> classes classifier.
- WRN16 is WRN-16-4, matching the SNN-RAT reference code.
- Every normalization preceding a spiking node is tdBN.
- Every spiking node uses V_th=1, tau=1, and the exact triangular SG.
"""

from __future__ import annotations

from typing import Optional, Sequence, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.framework.my_node import (
    ASSGrad,
    ASSGrad_G,
    ASSGrad_R,
    ASSGrad_S,
    ASSGrad_T,
    Atan1Grad,
    GauGrad,
    MyBaseNode,
    PDGrad,
    Poisson,
    QGateGrad,
    RectGrad,
    SigGrad,
    TriangleGrad,
)
from src.framework.tdbn import ThresholdDependentBatchNorm2d


def _make_surrogate(name, *, alpha, step, relax, beta_1, beta_2):
    key = name.lower()
    if key in {"triangle", "triangular"}:
        return TriangleGrad(gamma=alpha, requires_grad=False)
    if key == "atan":
        return Atan1Grad(alpha=alpha, requires_grad=False)
    if key == "rect":
        return RectGrad(alpha=alpha, requires_grad=False)
    if key == "qgate":
        return QGateGrad(alpha=alpha, requires_grad=False)
    if key == "sig":
        return SigGrad(alpha=alpha, requires_grad=False)
    if key == "gaussian":
        return GauGrad(alpha=alpha, requires_grad=False)
    if key == "assg":
        return ASSGrad(alpha=alpha, step=step, relax=relax, beta_1=beta_1, beta_2=beta_2, requires_grad=False)
    if key == "assg-t":
        return ASSGrad_T(alpha=alpha, step=step, relax=relax, beta_1=beta_1, beta_2=beta_2, requires_grad=False)
    if key == "assg-r":
        return ASSGrad_R(alpha=alpha, step=step, relax=relax, beta_1=beta_1, beta_2=beta_2, requires_grad=False)
    if key == "assg-s":
        return ASSGrad_S(alpha=alpha, step=step, relax=relax, beta_1=beta_1, beta_2=beta_2, requires_grad=False)
    if key == "assg-g":
        return ASSGrad_G(alpha=alpha, step=step, relax=relax, beta_1=beta_1, beta_2=beta_2, requires_grad=False)
    if key == "pdsg":
        return PDGrad(alpha=alpha, requires_grad=False)
    raise ValueError(f"Unsupported surrogate gradient: {name}")


def _node(
    node_type: Type[MyBaseNode],
    *,
    step: int,
    threshold: float,
    tau: float,
    sg_gamma: float,
    channels: Optional[int] = None,
):
    kwargs = dict(
        step=step,
        layer_by_layer=True,
        act_fun=TriangleGrad,
        threshold=threshold,
        tau=tau,
        sg_gamma=sg_gamma,
    )
    if channels is not None:
        kwargs["channels"] = channels
    return node_type(**kwargs)


class _SNNClassifierBase(nn.Module):
    def __init__(self, *, step, data_norm, encoder, sum_output):
        super().__init__()
        self.step = int(step)
        self.normalize = data_norm
        self.encoder_name = encoder
        self.encoder = Poisson() if encoder == "poi" else None
        self.sum_output = bool(sum_output)
        self.output_one_step = False

    def reset(self):
        for module in self.modules():
            if isinstance(module, MyBaseNode):
                module.n_reset()

    def _prepare_input(self, inputs):
        if self.normalize is not None:
            inputs = self.normalize(inputs)
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0).repeat(self.step, 1, 1, 1, 1)
        elif inputs.dim() == 5:
            if inputs.shape[0] == self.step:
                pass
            elif inputs.shape[1] == self.step:
                inputs = inputs.transpose(0, 1)
            else:
                raise ValueError(f"Cannot locate T={self.step} in input shape {tuple(inputs.shape)}")
        else:
            raise ValueError(f"Expected 4D/5D input, got {tuple(inputs.shape)}")
        self.reset()
        t, b = inputs.shape[:2]
        if t != self.step:
            raise ValueError(f"Expected T={self.step}, got {t}")
        inputs = inputs.reshape(t * b, *inputs.shape[2:])
        if self.encoder is not None:
            inputs = self.encoder(inputs)
        return inputs

    def _format_logits(self, logits):
        if logits.dim() != 2 or logits.shape[0] % self.step != 0:
            raise RuntimeError(f"Expected [T*B,C], got {tuple(logits.shape)}")
        b = logits.shape[0] // self.step
        logits = logits.reshape(self.step, b, -1).permute(1, 0, 2).contiguous()
        if self.output_one_step:
            return logits[:, int(self.output_one_step) - 1]
        if self.sum_output:
            return logits.mean(dim=1)
        return logits

    def set_backpropagation(self, mode, device=None, alpha=1.0, relax=1.5, beta_1=0.9, beta_2=0.9, SG="triangle"):
        for module in self.modules():
            if isinstance(module, MyBaseNode):
                surrogate = _make_surrogate(
                    SG,
                    alpha=alpha,
                    step=self.step,
                    relax=relax,
                    beta_1=beta_1,
                    beta_2=beta_2,
                )
                if device is not None:
                    surrogate = surrogate.to(device)
                module.act_fun = surrogate
                module.mode = mode


class SpikingConvTDBN(nn.Module):
    def __init__(self, in_channels, out_channels, *, node_type, step, threshold, tau, sg_gamma, tdbn_alpha):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = ThresholdDependentBatchNorm2d(out_channels, alpha=tdbn_alpha, v_th=threshold)
        self.node = _node(
            node_type,
            step=step,
            threshold=threshold,
            tau=tau,
            sg_gamma=sg_gamma,
            channels=out_channels,
        )

    def forward(self, x):
        return self.node(self.bn(self.conv(x)))


class VGG11SNN(_SNNClassifierBase):
    # SNN-RAT VGG11: [64,A], [128,256,A], [512,512,512,A], [512,512]
    _CONFIG: Sequence[object] = (64, "A", 128, 256, "A", 512, 512, 512, "A", 512, 512)

    def __init__(
        self,
        *,
        node_type,
        step=4,
        num_classes=10,
        data_norm=None,
        encoder="dir",
        sum_output=False,
        threshold=1.0,
        tau=1.0,
        sg_gamma=1.0,
        tdbn_alpha=1.0,
        dropout=0.0,
        **_,
    ):
        super().__init__(step=step, data_norm=data_norm, encoder=encoder, sum_output=sum_output)
        layers = []
        in_channels = 3
        for item in self._CONFIG:
            if item == "A":
                layers.append(nn.AvgPool2d(2))
            else:
                out_channels = int(item)
                layers.append(
                    SpikingConvTDBN(
                        in_channels,
                        out_channels,
                        node_type=node_type,
                        step=step,
                        threshold=threshold,
                        tau=tau,
                        sg_gamma=sg_gamma,
                        tdbn_alpha=tdbn_alpha,
                    )
                )
                in_channels = out_channels
        self.features = nn.Sequential(*layers)
        # 32x32 with three pools -> 4x4.
        self.fc1 = nn.Linear(512 * 4 * 4, 4096)
        self.node_fc1 = _node(node_type, step=step, threshold=threshold, tau=tau, sg_gamma=sg_gamma)
        self.drop1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(4096, 4096)
        self.node_fc2 = _node(node_type, step=step, threshold=threshold, tau=tau, sg_gamma=sg_gamma)
        self.drop2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc3 = nn.Linear(4096, num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, ThresholdDependentBatchNorm2d):
                # Keep the tdBN-specific alpha*Vth initialization.
                module.reset_parameters()
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, inputs):
        x = self._prepare_input(inputs)
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.drop1(self.node_fc1(self.fc1(x)))
        x = self.drop2(self.node_fc2(self.fc2(x)))
        x = self.fc3(x)
        return self._format_logits(x)


class WideSpikingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, *, stride, node_type, step, threshold, tau, sg_gamma, tdbn_alpha, dropout):
        super().__init__()
        self.equal_in_out = in_channels == out_channels
        self.bn1 = ThresholdDependentBatchNorm2d(in_channels, alpha=tdbn_alpha, v_th=threshold)
        self.node1 = _node(node_type, step=step, threshold=threshold, tau=tau, sg_gamma=sg_gamma, channels=in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = ThresholdDependentBatchNorm2d(out_channels, alpha=tdbn_alpha, v_th=threshold)
        self.node2 = _node(node_type, step=step, threshold=threshold, tau=tau, sg_gamma=sg_gamma, channels=out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.dropout = float(dropout)
        self.shortcut = None if self.equal_in_out else nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)

    def forward(self, x):
        if self.equal_in_out:
            activated = self.node1(self.bn1(x))
            shortcut = x
        else:
            activated = self.node1(self.bn1(x))
            shortcut = self.shortcut(activated)
        out = self.conv1(activated)
        out = self.node2(self.bn2(out))
        if self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        out = self.conv2(out)
        return shortcut + out


class WRN16SNN(_SNNClassifierBase):
    def __init__(
        self,
        *,
        node_type,
        step=4,
        num_classes=10,
        data_norm=None,
        encoder="dir",
        sum_output=False,
        widen_factor=4,
        dropout=0.0,
        depth=16,
        threshold=1.0,
        tau=1.0,
        sg_gamma=1.0,
        tdbn_alpha=1.0,
        **_,
    ):
        super().__init__(step=step, data_norm=data_norm, encoder=encoder, sum_output=sum_output)
        if depth != 16:
            raise ValueError("Paper configuration uses WRN depth 16")
        if widen_factor != 4:
            raise ValueError("Paper-aligned reference configuration uses WRN-16-4")
        n = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.conv1 = nn.Conv2d(3, channels[0], 3, padding=1, bias=False)
        self.block1 = self._make_group(channels[0], channels[1], n, 1, node_type, step, threshold, tau, sg_gamma, tdbn_alpha, dropout)
        self.block2 = self._make_group(channels[1], channels[2], n, 2, node_type, step, threshold, tau, sg_gamma, tdbn_alpha, dropout)
        self.block3 = self._make_group(channels[2], channels[3], n, 2, node_type, step, threshold, tau, sg_gamma, tdbn_alpha, dropout)
        self.bn = ThresholdDependentBatchNorm2d(channels[3], alpha=tdbn_alpha, v_th=threshold)
        self.node = _node(node_type, step=step, threshold=threshold, tau=tau, sg_gamma=sg_gamma, channels=channels[3])
        self.fc = nn.Linear(channels[3], num_classes)
        self._initialize_weights()

    @staticmethod
    def _make_group(in_c, out_c, blocks, stride, node_type, step, threshold, tau, sg_gamma, tdbn_alpha, dropout):
        layers = [WideSpikingBlock(
            in_c, out_c, stride=stride, node_type=node_type, step=step,
            threshold=threshold, tau=tau, sg_gamma=sg_gamma,
            tdbn_alpha=tdbn_alpha, dropout=dropout,
        )]
        for _ in range(1, blocks):
            layers.append(WideSpikingBlock(
                out_c, out_c, stride=1, node_type=node_type, step=step,
                threshold=threshold, tau=tau, sg_gamma=sg_gamma,
                tdbn_alpha=tdbn_alpha, dropout=dropout,
            ))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, ThresholdDependentBatchNorm2d):
                module.reset_parameters()
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, inputs):
        x = self._prepare_input(inputs)
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.node(self.bn(x))
        x = F.avg_pool2d(x, 8)
        x = x.view(x.shape[0], -1)
        x = self.fc(x)
        return self._format_logits(x)
