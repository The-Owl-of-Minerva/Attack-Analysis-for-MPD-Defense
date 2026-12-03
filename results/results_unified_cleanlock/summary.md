# VGG11 / WRN16 attack-grid summary

| Experiment | Network | Train | Gradient | Attack | Clean Acc (%) | Robust Acc (%) | Strict ASR (%) | Linf max | L2 mean |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | BIM | 72.46 | 0.12 | 99.83 | 0.031373 | 1.272332 |
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | CW | 72.46 | 0.04 | 99.94 | 0.115647 | 0.154660 |
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | FGSM | 72.46 | 15.36 | 79.29 | 0.031373 | 1.723367 |
| VGG11_MPD_noAT | VGG11 | no_at | ASSG | PGD | 72.46 | 0.15 | 99.79 | 0.031373 | 1.269128 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | BIM | 72.46 | 1.02 | 98.59 | 0.031373 | 1.375010 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | CW | 72.46 | 0.18 | 99.75 | 0.180064 | 0.322650 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | FGSM | 72.46 | 14.67 | 80.09 | 0.031373 | 1.721942 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTR | PGD | 72.46 | 1.17 | 98.39 | 0.031373 | 1.359563 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | BIM | 72.46 | 0.10 | 99.86 | 0.031373 | 1.306273 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | CW | 72.46 | 0.07 | 99.90 | 0.129656 | 0.189737 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | FGSM | 72.46 | 11.39 | 84.65 | 0.031373 | 1.723064 |
| VGG11_MPD_noAT | VGG11 | no_at | BPTT | PGD | 72.46 | 0.10 | 99.86 | 0.031373 | 1.302137 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | BIM | 92.82 | 0.00 | 100.00 | 0.031373 | 1.267394 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | CW | 92.82 | 0.00 | 100.00 | 0.226050 | 0.212744 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | FGSM | 92.82 | 11.90 | 87.22 | 0.031373 | 1.723354 |
| WRN16_MPD_noAT | WRN16 | no_at | ASSG | PGD | 92.82 | 0.00 | 100.00 | 0.031373 | 1.278448 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | BIM | 92.82 | 0.07 | 99.92 | 0.031373 | 1.318574 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | CW | 92.82 | 0.01 | 99.99 | 0.123167 | 0.417239 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | FGSM | 92.82 | 17.65 | 81.17 | 0.031373 | 1.723211 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTR | PGD | 92.82 | 0.07 | 99.92 | 0.031373 | 1.321404 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | BIM | 92.82 | 0.00 | 100.00 | 0.031373 | 1.273319 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | CW | 92.82 | 0.01 | 99.99 | 0.074113 | 0.251391 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | FGSM | 92.82 | 10.82 | 88.47 | 0.031373 | 1.723345 |
| WRN16_MPD_noAT | WRN16 | no_at | BPTT | PGD | 92.82 | 0.00 | 100.00 | 0.031373 | 1.284907 |

Notes:
- FGSM / PGD / BIM use Linf epsilon = 8/255 by default.
- PGD / BIM default to 7 steps and alpha = 0.01.
- CW is standard L2 C&W unless --cw_linf_cap is enabled.
- Strict ASR is conditioned on samples that were clean-correct.
