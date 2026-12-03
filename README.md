# SNN 对抗鲁棒性评估实验（ASSG + SA-PGD）

基于 CVPR 2026 论文 **Towards Reliable Evaluation of Adversarial Robustness for Spiking Neural Networks**（Jihang Wang, Dongcheng Zhao, Ruolin Chen, Qian Zhang, Yi Zeng；paperlink: https://arxiv.org/abs/2512.22522）的复现与扩展实验工程。

核心方法：
- **ASSG（Adaptive Sharpness Surrogate Gradient）**：输入依赖、时空自适应的代理梯度，缓解对抗攻击中的梯度消失。
- **SA-PGD（Stable Adaptive PGD）**：L1 归一化动量 + 自适应步长 + 逐步 L∞ 裁剪，使攻击在数百乃至数千步后仍持续增强。

本仓库在论文基础上扩展了 VGG11 / WRN-16-4 网络、MPD-SGR 训练、no-MPD 对照、CLEANLOCK 统一 clean 基线，以及 FGSM / PGD / BIM / C&W / APGD / SA-PGD 多种攻击的网格评估。

> 原始论文 README 已保留在 [docs/README_original.md](docs/README_original.md)。

---

## 目录结构

```
.
├── src/                      # 全部源码（Python 包，按职责分类）
│   ├── framework/            # 框架：神经元、网络、数据、工具
│   │   ├── my_node.py        #   脉冲神经元 + ASSG 代理梯度（ASSGrad 系列）
│   │   ├── models.py         #   模型构建入口 get_model
│   │   ├── snn_vgg_wrn.py    #   VGG11SNN / WRN16SNN
│   │   ├── sew_resnet.py     #   SEW-ResNet
│   │   ├── vggsnn.py         #   VGG-SNN
│   │   ├── tdbn.py           #   阈值依赖 BatchNorm
│   │   ├── dataset.py        #   数据加载 get_loaders
│   │   ├── utils.py          #   工具函数 / 归一化常量
│   │   ├── mpd_sgr_utils.py  #   MPD-SGR 前向与膜电位记录
│   │   └── visualization.py  #   梯度分布 / alpha 可视化
│   ├── attacks/              # 攻击算法
│   │   ├── attack.py         #   ASSG_SAPGD / My_APGD / SAPGD 等
│   │   ├── snn_classic_attacks.py  # FGSM / PGD / BIM / C&W（白盒，需代理梯度）
│   │   ├── snn_blackbox_attacks.py # 外部攻击统一适配层（见 docs/ATTACKS.md）
│   │   └── third_party/      #   Square / Sparse-RS / AutoAttack / MetaAttack
│   ├── training/             # 训练入口
│   │   ├── train.py / train_backup.py / train_with_resume.py / train_resume_strict.py
│   │   ├── train_mpd_sgr.py / train_mpd_sgr_at_paper.py
│   │   └── train_nomdp_paper_aligned.py
│   ├── evaluation/           # 评估入口
│   │   ├── evaluate.py                       # 通用 ASSG/SA-PGD 评估
│   │   ├── evaluate_vgg11_wrn16_grid.py      # VGG11/WRN16 网格评估
│   │   ├── evaluate_vgg11_wrn16_grid_cleanlock.py  # CLEANLOCK 统一基线版
│   │   ├── evaluate_apgd_sapgd_visual.py     # APGD/SA-PGD + 扰动可视化
│   │   ├── evaluate_mpd_sgr_assg_table.py    # MPD-SGR × ASSG 表
│   │   ├── verify_setup.py / validate_paper_config.py / VERIFY_noMPD_CHECKPOINTS.py
│   └── analysis/             # 结果分析与工具
│       ├── analyze_assg_mpd_attack.py
│       ├── compare_mpd_surrogate_overlap_v2.py
│       ├── MAKE_CLEANLOCK_EVALUATOR.py       # 由 grid 评估器生成 CLEANLOCK 版
│       └── MERGE_noMPD_6ATTACK_RESULTS.py    # 合并 no-MPD 六攻击结果
├── scripts/                  # PowerShell 运行脚本（从仓库根目录执行）
├── configs/                  # checkpoints*.json 实验清单
├── results/                  # 实验结论（summary 汇总；原始逐批数据不入库）
├── docs/                     # 说明文档、补丁笔记、验证报告、运行指令、原始 README
├── archive/                  # 大压缩包与 WRN16_5090_RUN 运行快照（不入库）
├── ckpt/                     # 模型权重（本地保留，不入库）
├── data/                     # 数据集（本地保留，不入库）
├── requirements.txt
└── .gitignore
```

---

## 环境

```
pip install -r requirements.txt
```

依赖：torch、torchvision、numpy、scipy、pandas、matplotlib、tqdm、einops、tonic、torchattacks、braincog 等。
正式实验使用 conda 环境 `mpd-paper`（运行脚本中已指定其 Python 路径，可按本机情况修改）。

---

## 运行方式

代码已组织为 Python 包，**统一从仓库根目录用 `python -m` 运行**，这样 `data/`、`ckpt/` 等相对路径仍指向根目录。

### 训练

```
python -m src.training.train --adv_training --pgd_iters 5 --eps 8 --alpha 4 --batch_size 256 --worker 4 --node_type LIF --save_dir AT --device_ids 0 --network SEWResNet19C --Robust_Loss AT --reg 0.004 --beta 10 --time_step 4 --dataset cifar10 --data_dir ./data
```

MPD-SGR / no-MPD 论文对齐训练见 `scripts/train_two_mpd_models.ps1`、`scripts/train_two_mpd_at_models.ps1`、`scripts/TRAIN_noMPD_4MODELS.ps1`、`scripts/train_paper_five_seeds.ps1`。

### 评估

```
python -m src.evaluation.evaluate --attack_type assg-sapgd --batch_size 256 --worker 4 --node_type LIF --network SEWResNet19C --pretrain AT/weight_c.pth --device_ids 0 --time_step 4 --dataset cifar10 --relax 1.5 --beta_1 0.9 --beta_2 0.9 --data_dir ./data
```

VGG11/WRN16 网格与 CLEANLOCK 统一评估见 `scripts/RUN_ATTACKS_FORMAL.ps1`、`scripts/RUN_noMPD_CLASSIC_4ATTACKS.ps1`、`scripts/RUN_noMPD_APGD_SAPGD.ps1`。

### 运行脚本

`scripts/*.ps1` 内部已改为 `python -m src.<类别>.<模块>` 调用，并把清单指向 `configs/`、输出指向 `results/`。**请在仓库根目录执行**，例如：

```
powershell -File scripts/RUN_ATTACKS_FORMAL.ps1
```

> 注意：脚本中的 `--data_dir .\data`、权重路径 `ckpt/...` 均相对根目录；从根目录运行即可正确解析。

---

## 实验结论

`results/` 下各子目录保存对应实验的汇总结果（`summary.csv` / `summary.md` / `clean_baseline.csv` 等）。
为控制仓库体积，逐批原始数据（`partial_batches.csv`）、扰动可视化图片与日志默认不入库（见 `.gitignore`），仅保留本地。

主要结果目录：
- `results_unified_cleanlock_AT_complete/`：MPD-noAT / MPD-AT × BPTT/BPTR/ASSG × FGSM/PGD/BIM/C&W 统一 CLEANLOCK 正式评估
- `results_noMPD_APGD_SAPGD_formal/`：no-MPD 模型 APGD/SA-PGD 正式评估
- `results_APGD_SAPGD_ALL4/`、`results_main_linf/`、`results_main_cw/` 等：早期对照实验

---

## ASSG 实现位置

- `src/framework/my_node.py`：`ASSGrad`（Atan）、`ASSGrad_R`（Rectangular）、`ASSGrad_T`（Triangular）、`ASSGrad_S`（Sigmoid）、`ASSGrad_G`（Gaussian）。
- `src/attacks/attack.py`：`ASSG_SAPGD` 等攻击类，通过 `model.module.set_backpropagation(...)` 切换代理梯度行为。

---

## 说明

- 本仓库为科研实验工程，权重（`ckpt/`）、数据集（`data/`）、大压缩包与运行快照（`archive/`）不随仓库分发，需自行准备。
- 升级实验前建议先在 `mpd-paper` 环境跑一次冒烟测试（`scripts/smoke_test_two_models.ps1`）确认环境可用。
