# VGG11 / WRN16 attack-grid summary

| Experiment | Network | Train | Gradient | Attack | Clean Acc (%) | Robust Acc (%) | Strict ASR (%) | Linf max | L2 mean |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | CW | 72.56 | 0.04 | 99.94 | 0.134546 | 0.155940 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | CW | 72.56 | 0.16 | 99.78 | 0.158642 | 0.322803 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | CW | 72.56 | 0.05 | 99.93 | 0.122752 | 0.190028 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | CW | 92.55 | 0.00 | 100.00 | 0.151875 | 0.212097 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | CW | 92.55 | 0.01 | 99.99 | 0.117191 | 0.415755 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | CW | 92.55 | 0.00 | 100.00 | 0.171642 | 0.249165 |

Notes:
- FGSM / PGD / BIM use Linf epsilon = 8/255 by default.
- PGD / BIM default to 7 steps and alpha = 0.01.
- CW is standard L2 C&W unless --cw_linf_cap is enabled.
- Strict ASR is conditioned on samples that were clean-correct.
