# MPD framework patch

Replace/add these files in the project root:

- `my_node.py` — membrane tensors are recorded only when `requires_mem=True`.
- `mpd_sgr_utils.py` — all valid layers are aggregated; default does not skip the final hidden node.
- `snn_vgg_wrn.py` — adds CIFAR VGG11 SNN and configurable WRN-16-k SNN.
- `models.py` — registers `VGG11` and `WRN16` and raises a clear error for unknown names.
- `train_mpd_sgr.py` — explicit BPTT training SG, first-batch MPD validation, atomic checkpointing, resume checks, and optional robust-best saving.

Important: `WRN16` does not uniquely specify width. The included default is WRN-16-4. Use `--wrn_widen_factor` to match the experiment protocol.

Syntax check:

```powershell
python -m py_compile .\my_node.py .\mpd_sgr_utils.py .\snn_vgg_wrn.py .\models.py .\train_mpd_sgr.py
```

A quick one-epoch framework test should use a new `--save_dir` and a small batch size before the 300-epoch run.
