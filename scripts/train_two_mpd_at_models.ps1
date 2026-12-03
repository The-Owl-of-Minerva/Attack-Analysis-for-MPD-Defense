$ErrorActionPreference = "Stop"

# ============================================================
# Paper-aligned MPD-SGR + Adversarial Training
#
# This script is controlled against the existing MPD-noAT
# training configuration:
#
#   - same dataset
#   - same network
#   - same optimizer
#   - same MPD-SGR parameters
#   - same random seed
#   - same timestep
#
# The main experimental difference is:
#
#   White-box PGD adversarial training
#
# Paper-explicit AT parameters:
#
#   epsilon = 2/255
#   PGD steps k = 2
#
# NOTE:
# The MPD-SGR paper does NOT explicitly report the PGD
# training step size alpha.
#
# Therefore, --alpha is intentionally NOT specified here.
# src/training/train_mpd_sgr_at_paper.py automatically uses:
#
#   alpha = epsilon / k = 1/255
#
# and records this as an implementation choice in the
# training log and checkpoint.
#
# Formal AT checkpoints are saved to separate directories,
# so existing MPD-noAT results will NOT be overwritten.
# ============================================================


$common = @(

  # -------------------------
  # Dataset
  # -------------------------
  "--dataset", "cifar10",
  "--data_dir", ".\data",

  # -------------------------
  # Training
  # -------------------------
  "--batch_size", "64",
  "--epochs", "300",
  "--device_ids", "0",
  "--worker", "4",

  # -------------------------
  # Optimizer
  # -------------------------
  "--lr", "0.1",
  "--momentum", "0.9",
  "--weight_decay", "0.0005",

  # -------------------------
  # SNN
  # -------------------------
  "--time_step", "4",
  "--encoder", "dir",
  "--v_threshold", "1.0",
  "--tau", "1.0",

  # -------------------------
  # Surrogate Gradient
  # -------------------------
  "--sg_gamma", "1.0",

  # -------------------------
  # tdBN
  # -------------------------
  "--tdbn_alpha", "1.0",

  # -------------------------
  # MPD-SGR
  # -------------------------
  "--mpd_eta", "0.05",
  "--mpd_gamma", "1.0",
  "--no-mpd_skip_last",
  "--strict_mpd_layers",
  "--min_mpd_layers", "2",

  # -------------------------
  # Reproducibility
  # -------------------------
  "--deterministic",
  "--seed", "3142",

  # -------------------------
  # Logging
  # -------------------------
  "--log_every", "50",

  # ==========================================================
  # Paper adversarial-training settings
  #
  # PGD:
  #   epsilon = 2/255
  #   k       = 2
  #
  # alpha is intentionally omitted.
  # Python resolves alpha = eps/k = 1/255.
  # ==========================================================
  "--adv_training",
  "--eps", "2",
  "--pgd_iters", "2"
)


# ============================================================
# VGG11 MPD-SGR + AT
# ============================================================

Write-Host ""
Write-Host "========================================"
Write-Host "Paper-aligned VGG11 MPD-SGR + AT"
Write-Host "Dataset : CIFAR-10"
Write-Host "T       : 4"
Write-Host "PGD-AT  : eps=2/255, steps=2"
Write-Host "alpha   : auto = eps/k = 1/255"
Write-Host "========================================"
Write-Host ""

& python -m src.training.train_mpd_sgr_at_paper `
  @common `
  --network VGG11 `
  --save_dir VGG11_MPD_AT_PAPER_EPS2_K2_A1

if ($LASTEXITCODE -ne 0) {
    throw "VGG11 paper MPD+AT training failed."
}

Write-Host ""
Write-Host "========================================"
Write-Host "VGG11 MPD+AT training completed."
Write-Host "========================================"
Write-Host ""


# ============================================================
# WRN-16-4 MPD-SGR + AT
# ============================================================

Write-Host ""
Write-Host "========================================"
Write-Host "Paper-aligned WRN-16-4 MPD-SGR + AT"
Write-Host "Dataset : CIFAR-10"
Write-Host "T       : 4"
Write-Host "PGD-AT  : eps=2/255, steps=2"
Write-Host "alpha   : auto = eps/k = 1/255"
Write-Host "========================================"
Write-Host ""

& python -m src.training.train_mpd_sgr_at_paper `
  @common `
  --network WRN16 `
  --wrn_widen_factor 4 `
  --save_dir WRN16_MPD_AT_PAPER_EPS2_K2_A1

if ($LASTEXITCODE -ne 0) {
    throw "WRN16 paper MPD+AT training failed."
}

Write-Host ""
Write-Host "========================================"
Write-Host "WRN16-4 MPD+AT training completed."
Write-Host "========================================"
Write-Host ""


# ============================================================
# Finished
# ============================================================

Write-Host ""
Write-Host "========================================"
Write-Host "Both formal MPD-SGR + AT models completed."
Write-Host ""
Write-Host "VGG11:"
Write-Host "ckpt\cifar10\VGG11\VGG11_MPD_AT_PAPER_EPS2_K2_A1"
Write-Host ""
Write-Host "WRN16:"
Write-Host "ckpt\cifar10\WRN16\WRN16_MPD_AT_PAPER_EPS2_K2_A1"
Write-Host "========================================"