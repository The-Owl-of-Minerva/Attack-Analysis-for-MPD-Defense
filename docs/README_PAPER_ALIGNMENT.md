# MPD-SGR paper-aligned training patch

## Replace/add these files in the project root

Replace: `my_node.py`, `models.py`, `snn_vgg_wrn.py`, `mpd_sgr_utils.py`,
`train_mpd_sgr.py`, `utils.py`, `dataset.py`, `train_two_mpd_models.ps1`.

Add: `tdbn.py`, `validate_paper_config.py`, `smoke_test_two_models.ps1`,
`train_paper_five_seeds.ps1`.

## Implemented paper requirements

- VGG11 and WRN-16-4 backbones based on the SNN-RAT reference architecture.
- Direct coding, T=4 for the requested CIFAR-10 table setting.
- LIF threshold `V_th=1`, decay `tau=1`, hard reset.
- Exact triangular surrogate gradient from Eq. (7), `gamma=1`.
- Threshold-dependent BatchNorm.
- Cross-entropy on logits averaged across timesteps; no TET-MSE term.
- Exact MPD Gaussian-overlap regularizer across all recorded `(layer,time,channel)` terms.
- `eta=0.05`, `gamma=1`.
- SGD, lr 0.1, cosine schedule, 300 epochs.
- Complete resumable checkpoint after every epoch.

## Important reproducibility boundary

The MPD-SGR paper does not report every implementation value. In particular,
the numerical value of tdBN's architecture-dependent `alpha`, batch size,
weight decay, and checkpoint-selection policy are not fully specified in the
paper. This package exposes `--tdbn_alpha`; the launch script uses `1.0`.
The batch size (64), momentum (0.9), WRN-16-4 width, and CIFAR normalization
follow the public SNN-RAT reference implementation where available.

Therefore this patch implements every explicit equation and reported setting,
and aligns the architectures to the cited prior implementation, but no third
party can honestly guarantee bit-for-bit reproduction without the authors'
MPD-SGR source/config files.

## Run

```powershell
Set-Location -LiteralPath "D:\西南财经大学\SNN与联邦学习处理\2026.7-8MPD攻击实验"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m py_compile .\my_node.py .\tdbn.py .\snn_vgg_wrn.py .\models.py .\mpd_sgr_utils.py .\train_mpd_sgr.py .\validate_paper_config.py
& .\smoke_test_two_models.ps1
& .\train_two_mpd_models.ps1
```

Outputs:

- `ckpt/cifar10/VGG11/VGG11_MPD_PAPER/`
- `ckpt/cifar10/WRN16/WRN16_MPD_PAPER/`

Use `weight_c.pth` for attacks and `checkpoint_latest.pth` for resume.
