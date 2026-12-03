# 外部攻击集成说明（Square / Sparse-RS / AutoAttack / MetaAttack）

本目录说明并入 `src/attacks/` 的四个外部攻击。它们通过 `src/attacks/snn_blackbox_attacks.py`
统一适配到 SNN 评估框架，源码位于 `src/attacks/third_party/<name>/`（各自保留原始 LICENSE）。

## 重要：这四个并不都是"无梯度攻击"

| 攻击 | 是否无梯度 | 威胁模型 | 对 SNN 的要求 |
|---|---|---|---|
| **Square Attack** | ✅ 纯无梯度（随机搜索） | Linf / L2 | 只需前向 logits |
| **Sparse-RS** | ✅ 纯无梯度（随机搜索） | **L0 / 补丁 / 边框**（稀疏） | 只需前向 logits |
| **AutoAttack** | ⚠️ 组合攻击 | Linf / L2 | 黑盒模式只需前向；梯度模式需代理梯度 |
| **MetaAttack** | ⚠️ 元学习黑盒 | L2 | 前向 + **预训练元模型权重** |

- **Square / Sparse-RS** 是真正的无梯度黑盒攻击，对 SNN 只做前向查询，不需要任何梯度设计框架。
- **AutoAttack** 是一个**组合**：APGD-CE / APGD-DLR / FAB 需要梯度，只有 Square 组件无梯度。
  - `autoattack-blackbox`：只跑 Square 组件（纯无梯度，安全）。
  - `autoattack-gradient`：跑完整组合，梯度组件通过 SNN 的 BPTT/BPTR/ASSG 代理梯度反传。
- **MetaAttack** 攻击时对目标 SNN 只做前向，但攻击方向来自一个**在 ANN 梯度上预训练的元模型**。
  需要元模型权重； shipped 权重在 VGG 上训练，迁移到 SNN 决策边界可能有域差。

## 输入约定

所有攻击接收 **[0,1] 原始像素、NCHW** 张量（与项目 `norm=False` 加载器一致，归一化在模型内部）。
SNN 前向被包装为返回 **[B,C] 连续分数**（时间步平均），而非二值脉冲——这是分数型攻击所需要的。

## 各攻击用法

### Square（无梯度）
```
python -m src.evaluation.evaluate_vgg11_wrn16_grid --manifest configs/checkpoints.json \
  --attacks square --epsilon 8 --bb_square_norm Linf --bb_n_queries 5000 --bb_square_p 0.8
```

### Sparse-RS（无梯度，稀疏威胁模型）
```
... --attacks sparse-rs --bb_sparse_norm L0 --bb_sparse_eps 150 --bb_n_queries 10000 --bb_sparse_p 0.3
```
`eps` 含义：L0=扰动像素数；patches=补丁面积；frames=边框宽度。**这不是 Linf/L2**。

### AutoAttack
```
# 纯无梯度（仅 Square）
... --attacks autoattack-blackbox --epsilon 8 --bb_n_queries 5000
# 完整组合（走代理梯度，扫描 bptt/bptr/assg）
... --attacks autoattack-gradient --gradients bptt bptr assg --epsilon 8
```

### MetaAttack（需元模型权重）
```
... --attacks metaattack --batch_size 1 \
  --bb_meta_checkpoint ckpt/metaattack/0.7234403cifar_VGG.pt --bb_meta_steps 1000
```
元模型权重已复制到 `ckpt/metaattack/0.7234403cifar_VGG.pt`（不入库）。
逐图攻击（batch=1）。若要在 SNN 上获得可靠结果，建议走"ANN 代理 → grad_gen → 元训练"路线重训元模型。

## 评估器中的处理

- 无梯度攻击（square / sparse-rs / autoattack-blackbox / metaattack）**跳过梯度循环**，
  在 `gradient=none` 标签下只运行一次。
- `autoattack-gradient` 仍扫描 `--gradients` 网格。
- 一键运行：`powershell -File scripts/RUN_BLACKBOX_ATTACKS.ps1`（从仓库根目录）。

## 冒烟测试

```
python -m tests.smoke_test_blackbox
```
用一个快速训练的小型 CNN 代理模型（模拟 SNN 的 [B,C] 输出）在 CUDA 上验证四种攻击真实可运行。
已通过：Square 94%→62%、Sparse-RS 94%→38%、AutoAttack 黑盒 94%→62%、AutoAttack 梯度 94%→56%、MetaAttack 元模型加载+前向。

## 对第三方代码的修改

- **autoattack**：内部绝对导入改为相对导入（`from autoattack.x` → `from .x`）。
- **sparse_rs**：修正 CPU/CUDA 索引张量设备不匹配（`b_all`/`be_all`/`ind_*`/frame mask 加 `device=`）。
- **metaattack**：去除 numba/options/pdb 硬依赖，老式 `name is 'x'` 改为 `==`，设备/超参可配置；
  权重加载去除 `net.` 前缀以匹配 Learner 结构。

## 来源与许可

- Square Attack / AutoAttack：https://github.com/fra31/auto-attack （MIT，见 third_party/autoattack/LICENSE）
- Sparse-RS：https://github.com/fra31/sparse-rs （见 third_party/sparse_rs/LICENSE）
- MetaAttack：ICLR 2020 meta-attack 官方实现（核心已 vendored 并现代化）
