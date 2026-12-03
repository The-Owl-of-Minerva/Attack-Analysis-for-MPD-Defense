MPD+AT upgrade package
======================

Files:
1. train_mpd_sgr.py
   Replace the current project-root train_mpd_sgr.py with this upgraded version.
   It remains backward-compatible with the existing MPD-noAT launcher because
   AT is OFF unless --adv_training is supplied.

2. train_two_mpd_at_models.ps1
   Put it in the project root and run it to train, sequentially:
     ckpt/cifar10/VGG11/VGG11_MPD_AT_PAPER
     ckpt/cifar10/WRN16/WRN16_MPD_AT_PAPER

Formal MPD+AT settings added:
  --adv_training
  --eps 8
  --alpha 4
  --pgd_iters 1

All current paper-aligned MPD settings are retained:
  T=4, Vth=1, tau=1, triangle SG gamma=1, tdBN,
  CE on time-averaged logits, mpd_eta=0.05, mpd_gamma=1,
  SGD lr=0.1, momentum=0.9, weight_decay=5e-4,
  cosine schedule, 300 epochs, WRN-16-4.

Important safety behavior:
- PGD-generated model gradients are cleared before the real MPD+AT backward.
- forward_with_mpd_sgr resets SNN state before recording adversarial membranes.
- resume checks include adv_training/eps/alpha/pgd_iters/mpd_eta so noAT and AT
  checkpoints cannot be silently mixed.
- formal AT is intentionally fixed to pgd_iters=1.

Run on Windows PowerShell (after activating the correct conda environment):
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\train_two_mpd_at_models.ps1

If you want to resume an interrupted AT run, run the individual command with
--resume auto and the SAME --save_dir. Do not resume from an MPD-noAT checkpoint.
