$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================"
Write-Host "MPD-SGR Unified CLEANLOCK Formal Evaluation"
Write-Host "============================================================"
Write-Host ""

# ============================================================
# Python environment
# ============================================================

$PYTHON = "C:\Users\lyzh0\Anaconda3\envs\mpd-paper\python.exe"

if (-not (Test-Path $PYTHON)) {
    throw "mpd-paper Python not found: $PYTHON"
}

& $PYTHON -c "import sys,torch; print('Python =',sys.executable); print('PyTorch =',torch.__version__); print('CUDA =',torch.cuda.is_available()); print('GPU =',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

if ($LASTEXITCODE -ne 0) {
    throw "Python / CUDA environment check failed."
}


# ============================================================
# Required files
# ============================================================

$REQUIRED_FILES = @(
    "configs/checkpoints.json",
    "src/evaluation/evaluate_vgg11_wrn16_grid_cleanlock.py",
    "src/evaluation/evaluate_vgg11_wrn16_grid.py",
    "src/attacks/snn_classic_attacks.py",
    "src/framework/dataset.py",
    "src/framework/models.py",
    "src/framework/my_node.py",
    "src/framework/snn_vgg_wrn.py",
    "src/framework/tdbn.py",
    "src/framework/utils.py"
)

Write-Host ""
Write-Host "Checking required files..."

foreach ($FILE in $REQUIRED_FILES) {
    if (-not (Test-Path $FILE)) {
        throw "Required file not found: $FILE"
    }

    Write-Host "[OK] $FILE"
}


# ============================================================
# Strict checkpoint verification
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "Verifying all checkpoints"
Write-Host "============================================================"

& $PYTHON -m src.evaluation.verify_setup --manifest "configs/checkpoints.json"

if ($LASTEXITCODE -ne 0) {
    throw "Checkpoint verification failed."
}


# ============================================================
# Output directory
# ============================================================

$OUT_DIR = "results/results_unified_cleanlock_AT_complete"

if (Test-Path $OUT_DIR) {

    Write-Host ""
    Write-Host "Removing old output directory:"
    Write-Host "  $OUT_DIR"

    Remove-Item -Recurse -Force $OUT_DIR
}


# ============================================================
# Formal evaluation arguments
# ============================================================

$ARGS = @(

    "--manifest", "configs/checkpoints.json",

    "--dataset", "cifar10",

    "--data_dir", ".\data",

    "--device_ids", "0",

    # --------------------------------------------------------
    # Unified DataLoader
    # --------------------------------------------------------

    "--batch_size", "8",

    "--worker", "0",

    # --------------------------------------------------------
    # SNN architecture
    # --------------------------------------------------------

    "--time_step", "4",

    "--node_type", "LIF",

    "--encoder", "dir",

    "--wrn_widen_factor", "4",

    "--vgg_dropout", "0",

    "--wrn_dropout", "0",

    # --------------------------------------------------------
    # BPTT
    # --------------------------------------------------------

    "--bptt_sg", "triangle",

    "--bptt_alpha", "1.0",

    # --------------------------------------------------------
    # ASSG
    # --------------------------------------------------------

    "--assg_sg", "assg",

    "--assg_a", "0.425",

    "--relax", "1.5",

    "--beta_1", "0.9",

    "--beta_2", "0.9",

    # --------------------------------------------------------
    # Three gradient modes
    # --------------------------------------------------------

    "--gradients",
    "bptt",
    "bptr",
    "assg",

    # --------------------------------------------------------
    # Four attacks
    # --------------------------------------------------------

    "--attacks",
    "fgsm",
    "pgd",
    "bim",
    "cw",

    # --------------------------------------------------------
    # FGSM / PGD / BIM
    # --------------------------------------------------------

    "--epsilon", "8",

    "--pgd_steps", "7",

    "--bim_steps", "7",

    "--iter_alpha", "0.01",

    # --------------------------------------------------------
    # C&W-L2
    # --------------------------------------------------------

    "--cw_c_values",
    "0.01",
    "0.1",
    "1",
    "10",
    "100",

    "--cw_steps", "50",

    "--cw_lr", "0.01",

    "--cw_kappa", "0",

    "--cw_early_stop",

    "--no-cw_linf_cap",

    # --------------------------------------------------------
    # Complete CIFAR-10 test set
    # --------------------------------------------------------

    "--seed", "2026",

    "--max_batches", "-1",

    # Do not mix previous partial results.
    "--no-resume_eval",

    "--out_dir", $OUT_DIR
)


Write-Host ""
Write-Host "============================================================"
Write-Host "Starting full formal evaluation"
Write-Host "============================================================"

Write-Host "Models      = VGG11 / WRN16"
Write-Host "Training    = MPD-noAT / MPD-AT"
Write-Host "Gradients   = BPTT / BPTR / ASSG"
Write-Host "Attacks     = FGSM / PGD / BIM / CW"
Write-Host "Batch size  = 8 for all attacks"
Write-Host "Clean rule  = CLEANLOCK"
Write-Host "Output      = $OUT_DIR"
Write-Host ""

& $PYTHON -m src.evaluation.evaluate_vgg11_wrn16_grid_cleanlock @ARGS

if ($LASTEXITCODE -ne 0) {
    throw "Formal evaluation failed with exit code $LASTEXITCODE"
}


Write-Host ""
Write-Host "============================================================"
Write-Host "ALL FORMAL ATTACKS FINISHED"
Write-Host "============================================================"

Write-Host ""
Write-Host "Canonical clean baseline:"
Write-Host "  $OUT_DIR\clean_baseline.csv"

Write-Host ""
Write-Host "Formal summary:"
Write-Host "  $OUT_DIR\summary.csv"
Write-Host "  $OUT_DIR\summary.md"

Write-Host ""
Write-Host "Batch-level results:"
Write-Host "  $OUT_DIR\partial_batches.csv"

Write-Host ""
Write-Host "Log:"
Write-Host "  $OUT_DIR\evaluation.log"