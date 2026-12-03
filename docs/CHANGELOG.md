# Required changes applied

- Corrected LIF dynamics to `U_t = tau * U_reset_(t-1) + I_t`.
- Fixed `V_th=1.0`, `tau=1.0` defaults for MPD training.
- Added exact triangular surrogate gradient with interval `[-gamma,+gamma]`.
- Added tdBN and replaced ordinary BN in VGG11/WRN16.
- Rebuilt VGG11 to the cited SNN-RAT VGG11 layout.
- Fixed WRN16 to WRN-16-4.
- Removed TET-MSE from MPD training; task loss is CE on mean logits.
- Set MPD coefficient default to `eta=0.05` and overlap `gamma=1`.
- Changed MPD aggregation to include all `(layer,time,channel)` overlap terms.
- Kept all spiking layers; the final ordinary Linear classifier is excluded naturally.
- Added strict first-batch membrane-layer validation.
- Added full epoch checkpoint, best clean weight, final weight, and resume validation.
- Added one-command two-model launcher and optional five-seed launcher.
- Aligned CIFAR-10 normalization with the cited SNN-RAT public implementation.
