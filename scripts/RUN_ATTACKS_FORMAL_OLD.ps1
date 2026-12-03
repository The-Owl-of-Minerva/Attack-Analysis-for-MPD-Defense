$ErrorActionPreference = "Stop"

# ============================================================
# MPD-SGR VGG11 / WRN16 统一正式白盒攻击实验
#
# 统一原则：
#   1. FGSM / PGD / BIM / C&W 不再拆分 Stage
#   2. 四种攻击使用同一个 Python 进程
#   3. 四种攻击使用同一个 DataLoader
#   4. 四种攻击使用同一个 batch_size
#   5. BPTT / BPTR / ASSG 使用同一套实验入口
#   6. 每个 checkpoint 只允许一个 canonical clean baseline
#   7. 所有攻击共享同一个 clean-correct mask / strict-ASR 分母
#   8. 本次正式重跑不复用旧 partial 结果
#
# 实验：
#   Network:
#       VGG11
#       WRN16
#
#   Gradient:
#       BPTT
#       BPTR
#       ASSG
#
#   Attack:
#       FGSM
#       PGD
#       BIM
#       C&W-L2
#
#   Dataset:
#       CIFAR-10
#
#   Time step:
#       T = 4
#
# ============================================================


Write-Host ""
Write-Host "============================================================"
Write-Host "MPD-SGR Unified CLEANLOCK White-box Evaluation"
Write-Host "============================================================"
Write-Host ""


# ============================================================
# 0. Python 环境
# ============================================================

$PYTHON_MPD = "C:\Users\lyzh0\Anaconda3\envs\mpd-paper\python.exe"
$PYTHON_310 = "C:\Users\lyzh0\AppData\Local\Programs\Python\Python310\python.exe"

$PYTHON = $null


# ------------------------------------------------------------
# 优先使用 mpd-paper
# ------------------------------------------------------------

if (Test-Path $PYTHON_MPD) {

    Write-Host "Checking mpd-paper environment:"
    Write-Host "  $PYTHON_MPD"

    & $PYTHON_MPD -c "import torch, torchvision, numpy, einops, tqdm, braincog; print('ENVIRONMENT_OK')"

    if ($LASTEXITCODE -eq 0) {

        $PYTHON = $PYTHON_MPD

        Write-Host ""
        Write-Host "[OK] Using mpd-paper environment."
    }
    else {

        Write-Host ""
        Write-Host "[WARNING] mpd-paper environment is incomplete."
        Write-Host "Trying Python 3.10..."
    }
}


# ------------------------------------------------------------
# 备用 Python 3.10
# ------------------------------------------------------------

if ($null -eq $PYTHON) {

    if (-not (Test-Path $PYTHON_310)) {
        throw "Python 3.10 not found: $PYTHON_310"
    }

    Write-Host ""
    Write-Host "Checking Python 3.10 environment:"
    Write-Host "  $PYTHON_310"

    & $PYTHON_310 -c "import torch, torchvision, numpy, einops, tqdm, braincog; print('ENVIRONMENT_OK')"

    if ($LASTEXITCODE -ne 0) {
        throw "Neither mpd-paper nor Python 3.10 has all required packages."
    }

    $PYTHON = $PYTHON_310

    Write-Host ""
    Write-Host "[OK] Using Python 3.10 environment."
}


# ============================================================
# 1. Python / PyTorch / CUDA / GPU 信息
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "Python / PyTorch / CUDA information"
Write-Host "============================================================"

& $PYTHON -c "import sys, torch; print('Python       =', sys.executable); print('PyTorch      =', torch.__version__); print('CUDA build   =', torch.version.cuda); print('CUDA usable  =', torch.cuda.is_available()); print('GPU          =', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('VRAM GiB     =', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2) if torch.cuda.is_available() else 0)"

if ($LASTEXITCODE -ne 0) {
    throw "Python / CUDA environment check failed."
}


# ============================================================
# 2. 检查文件
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "Checking experiment files"
Write-Host "============================================================"

$REQUIRED_FILES = @(

    "configs/checkpoints.json",

    # 原始 evaluator
    "src/evaluation/evaluate_vgg11_wrn16_grid.py",

    # CLEANLOCK 生成器：
    # 用于产生 src/evaluation/evaluate_vgg11_wrn16_grid_cleanlock.py
    "src/analysis/MAKE_CLEANLOCK_EVALUATOR.py",

    "src/attacks/snn_classic_attacks.py",
    "src/framework/dataset.py",
    "src/framework/models.py",
    "src/framework/my_node.py",
    "src/framework/snn_vgg_wrn.py",
    "src/framework/tdbn.py",
    "src/framework/utils.py"
)


foreach ($FILE in $REQUIRED_FILES) {

    if (-not (Test-Path $FILE)) {
        throw "Required file not found: $FILE"
    }

    Write-Host "[OK] $FILE"
}


# ============================================================
# 3. 生成 CLEANLOCK evaluator
#
# 原始 src/evaluation/evaluate_vgg11_wrn16_grid.py 不覆盖。
#
# CLEANLOCK 的作用：
#   - 每个 checkpoint 只完整计算一次 clean prediction
#   - FGSM / PGD / BIM / CW 全部复用这份 clean prediction
#   - BPTT / BPTR / ASSG 也全部复用
#   - strict_ASR 的 clean-correct 分母完全固定
#   - 最终 summary 若 clean_acc 不一致则直接报错
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "Generating CLEANLOCK evaluator"
Write-Host "============================================================"

& $PYTHON -m src.analysis.MAKE_CLEANLOCK_EVALUATOR

if ($LASTEXITCODE -ne 0) {
    throw "Failed to create CLEANLOCK evaluator."
}


$EVALUATOR = "src.evaluation.evaluate_vgg11_wrn16_grid_cleanlock"

if (-not (Test-Path $EVALUATOR)) {
    throw "CLEANLOCK evaluator was not created: $EVALUATOR"
}

Write-Host "[OK] $EVALUATOR"


# ============================================================
# 4. 正式输出目录
#
# 这次从零重跑。
# 防止旧的：
#   batch_size=32 Linf
#   batch_size=8 CW
# 结果混入新的统一实验。
# ============================================================

$OUT_DIR = "results/results_unified_cleanlock"


if (Test-Path $OUT_DIR) {

    Write-Host ""
    Write-Host "Removing old unified result directory:"
    Write-Host "  $OUT_DIR"

    Remove-Item -Recurse -Force $OUT_DIR
}


# ============================================================
# 5. 统一实验参数
#
# 这里没有 Stage 1 / Stage 2。
#
# 所有攻击：
#   FGSM
#   PGD
#   BIM
#   CW
#
# 全部：
#   batch_size = 8
#   worker = 0
#   same seed
#   same DataLoader
#   same Python process
#   same output directory
#
# 为什么 batch_size=8：
#   CW 显存需求最高，所以以 CW 能稳定运行的 batch 为统一标准。
#   这样不会再出现：
#       Linf batch=32
#       CW   batch=8
#   的实验协议差异。
# ============================================================

$ARGS = @(

    # --------------------------------------------------------
    # Manifest / dataset
    # --------------------------------------------------------

    "--manifest", "configs/checkpoints.json",

    "--dataset", "cifar10",

    "--data_dir", ".\data",


    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    "--device_ids", "0",


    # --------------------------------------------------------
    # 完全统一的 DataLoader 参数
    # --------------------------------------------------------

    "--batch_size", "8",

    # worker=0：
    # 正式重跑时进一步消除 Windows 多进程 DataLoader
    # 对可重复性的潜在影响。
    "--worker", "0",


    # --------------------------------------------------------
    # SNN architecture
    # --------------------------------------------------------

    "--time_step", "4",

    "--node_type", "LIF",

    "--encoder", "dir",

    "--wrn_widen_factor", "4",


    # --------------------------------------------------------
    # BPTT
    #
    # MPD-SGR 训练对应的 triangular surrogate
    # gamma = 1.0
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
    # 三种攻击梯度
    # --------------------------------------------------------

    "--gradients",

    "bptt",

    "bptr",

    "assg",


    # --------------------------------------------------------
    # 四种攻击：
    #
    # 不再分开 CW。
    # 四种攻击统一由同一个 evaluator 调用。
    # --------------------------------------------------------

    "--attacks",

    "fgsm",

    "pgd",

    "bim",

    "cw",


    # --------------------------------------------------------
    # FGSM / PGD / BIM 的 Linf 参数
    #
    # epsilon = 8 / 255
    # --------------------------------------------------------

    "--epsilon", "8",


    # PGD:
    # k = 7
    # alpha = 0.01
    # random start = True
    "--pgd_steps", "7",


    # BIM:
    # k = 7
    # alpha = 0.01
    # random start = False
    "--bim_steps", "7",


    # PGD / BIM step size
    "--iter_alpha", "0.01",


    # --------------------------------------------------------
    # C&W-L2
    #
    # 注意：
    # CW 与其它攻击统一使用同一 DataLoader / batch / clean baseline，
    # 但 CW 本身仍然是标准 L2 C&W。
    #
    # 这不是把 CW 改造成 PGD。
    # 只是实验入口和 clean baseline 完全统一。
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


    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    "--seed", "2026",


    # --------------------------------------------------------
    # 完整 CIFAR-10 Test Set
    # --------------------------------------------------------

    "--max_batches", "-1",


    # --------------------------------------------------------
    # 本次必须是 fresh formal run
    #
    # 不使用之前 batch=32 / batch=8 的任何缓存。
    # --------------------------------------------------------

    "--no-resume_eval",


    # --------------------------------------------------------
    # 单一输出目录
    # --------------------------------------------------------

    "--out_dir", $OUT_DIR
)


# ============================================================
# 6. 打印正式实验协议
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "Unified formal protocol"
Write-Host "============================================================"

Write-Host ""
Write-Host "Dataset      = CIFAR-10"
Write-Host "Time step    = 4"
Write-Host "Batch size   = 8"
Write-Host "Worker       = 0"
Write-Host ""
Write-Host "Gradients    = BPTT / BPTR / ASSG"
Write-Host "Attacks      = FGSM / PGD / BIM / CW"
Write-Host ""
Write-Host "Linf epsilon = 8/255"
Write-Host "PGD steps    = 7"
Write-Host "BIM steps    = 7"
Write-Host "iter alpha   = 0.01"
Write-Host ""
Write-Host "CW c values  = 0.01 / 0.1 / 1 / 10 / 100"
Write-Host "CW steps     = 50"
Write-Host "CW lr        = 0.01"
Write-Host "CW kappa     = 0"
Write-Host ""
Write-Host "Clean rule   = ONE canonical clean baseline per checkpoint"
Write-Host "Resume       = OFF for this fresh formal run"
Write-Host "Output       = $OUT_DIR"
Write-Host ""


# ============================================================
# 7. 一次性执行全部攻击
#
# 这里只有一次 evaluator 调用。
#
# 不再有：
#   $LINF_ARGS
#   $CW_ARGS
#   Stage 1
#   Stage 2
#
# ============================================================

Write-Host "============================================================"
Write-Host "STARTING ALL ATTACKS IN ONE UNIFIED RUN"
Write-Host "============================================================"
Write-Host ""

& $PYTHON -m $EVALUATOR @ARGS


if ($LASTEXITCODE -ne 0) {

    throw "Unified CLEANLOCK evaluation failed with exit code $LASTEXITCODE"
}


# ============================================================
# 8. 完成
# ============================================================

Write-Host ""
Write-Host "============================================================"
Write-Host "ALL UNIFIED FORMAL ATTACKS FINISHED"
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

Write-Host "Evaluation log:"
Write-Host "  $OUT_DIR\evaluation.log"

Write-Host ""

Write-Host "Primary metric:"
Write-Host "  robust_acc"

Write-Host ""

Write-Host "Interpretation:"
Write-Host "  Lower robust_acc = stronger attack"

Write-Host ""

Write-Host "CLEANLOCK requirement:"
Write-Host "  For the same checkpoint, clean_acc must be IDENTICAL"
Write-Host "  for every BPTT / BPTR / ASSG x FGSM / PGD / BIM / CW row."

Write-Host ""

Write-Host "If clean_acc is inconsistent, the CLEANLOCK evaluator should"
Write-Host "raise an error instead of accepting the result as formal output."

Write-Host ""
