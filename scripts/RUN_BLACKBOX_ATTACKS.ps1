$ErrorActionPreference = "Stop"

# ============================================================
# External / black-box attacks on the SNN checkpoints.
# Run from the REPO ROOT:  powershell -File scripts/RUN_BLACKBOX_ATTACKS.ps1
#
# Gradient-free attacks (square / sparse-rs / autoattack-blackbox / metaattack)
# run once under gradient label "none".  autoattack-gradient sweeps the
# BPTT/BPTR/ASSG surrogate grid.
# ============================================================

$PYTHON = "C:\Users\lyzh0\Anaconda3\envs\mpd-paper\python.exe"
if (-not (Test-Path $PYTHON)) { $PYTHON = "python" }

$OUT_DIR = "results/results_blackbox"

# ---- 1. Gradient-free attacks (no surrogate gradient needed) ----
& $PYTHON -m src.evaluation.evaluate_vgg11_wrn16_grid `
  --manifest configs/checkpoints.json `
  --dataset cifar10 --data_dir .\data --device_ids 0 `
  --time_step 4 --node_type LIF --encoder dir --wrn_widen_factor 4 `
  --batch_size 8 --worker 0 `
  --attacks square sparse-rs autoattack-blackbox `
  --epsilon 8 `
  --bb_n_queries 5000 `
  --bb_square_norm Linf --bb_square_p 0.8 `
  --bb_sparse_norm L0 --bb_sparse_eps 150 --bb_sparse_p 0.3 `
  --seed 2026 --max_batches -1 --no-resume_eval `
  --out_dir $OUT_DIR
if ($LASTEXITCODE -ne 0) { throw "gradient-free black-box evaluation failed" }

# ---- 2. AutoAttack full ensemble through the SNN surrogate gradient ----
& $PYTHON -m src.evaluation.evaluate_vgg11_wrn16_grid `
  --manifest configs/checkpoints.json `
  --dataset cifar10 --data_dir .\data --device_ids 0 `
  --time_step 4 --node_type LIF --encoder dir --wrn_widen_factor 4 `
  --batch_size 8 --worker 0 `
  --gradients bptt bptr assg `
  --attacks autoattack-gradient `
  --epsilon 8 `
  --bptt_sg triangle --bptt_alpha 1.0 `
  --assg_sg assg --assg_a 0.425 --relax 1.5 --beta_1 0.9 --beta_2 0.9 `
  --seed 2026 --max_batches -1 --no-resume_eval `
  --out_dir "results/results_autoattack_gradient"
if ($LASTEXITCODE -ne 0) { throw "autoattack-gradient evaluation failed" }

# ---- 3. MetaAttack (requires pretrained meta-model checkpoint) ----
# Uncomment after confirming the meta checkpoint path:
# & $PYTHON -m src.evaluation.evaluate_vgg11_wrn16_grid `
#   --manifest configs/checkpoints.json `
#   --dataset cifar10 --data_dir .\data --device_ids 0 `
#   --time_step 4 --node_type LIF --encoder dir --wrn_widen_factor 4 `
#   --batch_size 1 --worker 0 `
#   --attacks metaattack `
#   --bb_meta_checkpoint ckpt/metaattack/0.7234403cifar_VGG.pt `
#   --bb_meta_steps 1000 --bb_meta_search 5 `
#   --seed 2026 --max_batches -1 --no-resume_eval `
#   --out_dir "results/results_metaattack"

Write-Host "`nDONE: black-box attacks. Results in $OUT_DIR"
