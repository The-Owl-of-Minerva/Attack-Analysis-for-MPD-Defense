$ErrorActionPreference = "Stop"

$common = @(
  "--dataset", "cifar10",
  "--data_dir", ".\data",
  "--batch_size", "64",
  "--epochs", "300",
  "--device_ids", "0",
  "--worker", "4",
  "--lr", "0.1",
  "--momentum", "0.9",
  "--weight_decay", "0.0005",
  "--time_step", "4",
  "--encoder", "dir",
  "--v_threshold", "1.0",
  "--tau", "1.0",
  "--sg_gamma", "1.0",
  "--tdbn_alpha", "1.0",
  "--mpd_eta", "0.05",
  "--mpd_gamma", "1.0",
  "--no-mpd_skip_last",
  "--strict_mpd_layers",
  "--min_mpd_layers", "2",
  "--deterministic",
  "--seed", "3142",
  "--log_every", "50"
)

Write-Host "========================================"
Write-Host "Paper-aligned VGG11 MPD-SGR"
Write-Host "========================================"
& python -m src.training.train_mpd_sgr @common --network VGG11 --save_dir VGG11_MPD_PAPER
if ($LASTEXITCODE -ne 0) { throw "VGG11 training failed." }

Write-Host "========================================"
Write-Host "Paper-aligned WRN-16-4 MPD-SGR"
Write-Host "========================================"
& python -m src.training.train_mpd_sgr @common --network WRN16 --wrn_widen_factor 4 --save_dir WRN16_MPD_PAPER
if ($LASTEXITCODE -ne 0) { throw "WRN16 training failed." }

Write-Host "Both paper-aligned MPD-SGR models completed."
