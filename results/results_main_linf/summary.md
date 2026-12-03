# VGG11 / WRN16 attack-grid summary

| Experiment | Network | Train | Gradient | Attack | Clean Acc (%) | Robust Acc (%) | Strict ASR (%) | Linf max | L2 mean |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | BIM | 72.35 | 0.14 | 99.81 | 0.031373 | 1.272268 |
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | FGSM | 72.35 | 15.44 | 79.09 | 0.031373 | 1.723377 |
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | PGD | 72.35 | 0.19 | 99.74 | 0.031373 | 1.269253 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | BIM | 72.35 | 0.91 | 98.74 | 0.031373 | 1.375560 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | FGSM | 72.35 | 14.81 | 79.89 | 0.031373 | 1.723528 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | PGD | 72.35 | 1.26 | 98.26 | 0.031373 | 1.359835 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | BIM | 72.35 | 0.16 | 99.78 | 0.031373 | 1.306648 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | FGSM | 72.35 | 11.54 | 84.41 | 0.031373 | 1.723388 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | PGD | 72.35 | 0.11 | 99.85 | 0.031373 | 1.302575 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | BIM | 92.74 | 0.00 | 100.00 | 0.031373 | 1.267406 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | FGSM | 92.74 | 11.48 | 87.71 | 0.031373 | 1.723355 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | PGD | 92.74 | 0.00 | 100.00 | 0.031373 | 1.278324 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | BIM | 92.74 | 0.07 | 99.92 | 0.031373 | 1.318493 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | FGSM | 92.74 | 17.82 | 81.01 | 0.031373 | 1.723201 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | PGD | 92.74 | 0.05 | 99.95 | 0.031373 | 1.321298 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | BIM | 92.74 | 0.00 | 100.00 | 0.031373 | 1.273039 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | FGSM | 92.74 | 10.65 | 88.63 | 0.031373 | 1.723368 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | PGD | 92.74 | 0.00 | 100.00 | 0.031373 | 1.285007 |

Notes:
- FGSM / PGD / BIM use Linf epsilon = 8/255 by default.
- PGD / BIM default to 7 steps and alpha = 0.01.
- CW is standard L2 C&W unless --cw_linf_cap is enabled.
- Strict ASR is conditioned on samples that were clean-correct.
