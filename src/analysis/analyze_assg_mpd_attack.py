"""
analyze_assg_mpd_attack.py

Purpose
-------
Compare membrane potential distribution (MPD) under:
1) clean images
2) PGD adversarial images
3) APGD adversarial images
4) ASSG-SAPGD adversarial images

Put this file in the root folder of your ASSG repository, next to:
attack.py, dataset.py, evaluate.py, models.py, my_node.py.

Example
-------
python analyze_assg_mpd_attack.py \
  --dataset cifar10 \
  --network SEWResNet19C \
  --pretrain AT/weight_c.pth \
  --data_dir ./data \
  --device_ids 0 \
  --batch_size 32 \
  --max_batches 5 \
  --time_step 4 \
  --out_dir ./figures/assg_mpd_attack

Notes
-----
- This script does NOT retrain the model.
- It only loads an existing checkpoint, generates adversarial samples, then records MPD.
- For MPD we record centered membrane potential: U - threshold.
"""

# 上面这一大段是文件说明字符串，不参与实际计算，说明这个脚本的用途、运行方式和注意事项。

""""""
#这个代码包，是做这个工作：
#这个代码是在比较 clean 和不同攻击方法下，SNN 的膜电位分布是否向阈值附近集中，以及这种变化和攻击鲁棒性之间有什么关系。
""""""

# 导入命令行参数解析库，用来读取 --dataset、--batch_size 等参数。
import argparse

# 导入 csv 库，用来把统计结果保存成 CSV 表格。
import csv

# 导入 os 库，用来处理路径、创建文件夹、判断文件是否存在。
import os

# 导入 random 库，用来设置 Python 随机种子。
import random

# 从 typing 中导入类型标注工具，方便说明变量类型。
from typing import Dict, List, Tuple

# 导入 numpy，用于数组处理、均值计算、保存 npz 文件。
import numpy as np

# 导入 PyTorch 主库。
import torch

# 导入 PyTorch 的函数式接口，这里实际没有明显使用到 F。
import torch.nn.functional as F

# 导入 torchattacks，对抗攻击库，这里用于 PGD 攻击。
import torchattacks

# 导入 tqdm，用来显示循环进度条。
from tqdm import tqdm

# 从 attack.py 中导入 ASSG-SAPGD 攻击和自定义 APGD 攻击。
from src.attacks.attack import ASSG_SAPGD, My_APGD

# 从 dataset.py 中导入数据加载函数。
from src.framework.dataset import get_loaders

# 从 models.py 中导入模型构建函数。
from src.framework.models import get_model

# 从 my_node.py 中导入各种 SNN 神经元节点类。
from src.framework.my_node import MyBaseNode, MyLIFNode, MyIFNode, MyLIFNode2, PSNode


# 定义读取命令行参数的函数。
def get_args():

    # 创建一个参数解析器对象。
    parser = argparse.ArgumentParser()

    # 设置数据集参数，可选 cifar10、cifar100、svhn、dvsc，默认 cifar10。
    parser.add_argument('--dataset', default='cifar10', type=str, choices=['cifar10', 'cifar100', 'svhn', 'dvsc'])

    # 设置网络结构名称，默认 SEWResNet19C。
    parser.add_argument('--network', default='SEWResNet19C', type=str)

    # 设置数据集所在路径，默认 ./data。
    parser.add_argument('--data_dir', default='./data', type=str)

    # 设置预训练模型 checkpoint 路径；required=True 表示运行时必须提供。
    parser.add_argument('--pretrain', required=True, type=str,
                        help='Checkpoint path. Can be full path or relative to ./ckpt/{dataset}/{network}/')

    # 设置 batch size，默认每批 32 张图片。
    parser.add_argument('--batch_size', default=32, type=int)

    # 设置数据加载线程数，默认 2。
    parser.add_argument('--worker', default=2, type=int)

    # 设置使用哪些 GPU 编号，默认使用第 0 张 GPU；nargs='+' 表示可以输入多个编号。
    parser.add_argument('--device_ids', default=[0], type=int, nargs='+')

    # 设置 SNN 的时间步长，默认 2。
    parser.add_argument('--time_step', default=2, type=int)

    # 设置神经元类型，默认 LIF。
    parser.add_argument('--node_type', default='LIF', type=str, choices=['LIF', 'IF', 'LIF2', 'PSN'])

    # 设置编码方式，默认 dir。
    parser.add_argument('--encoder', default='dir', type=str)

    # 设置扰动半径 epsilon，输入是像素尺度，比如 8 表示 8/255。
    parser.add_argument('--epsilon', default=8, type=float, help='epsilon in pixel scale, e.g. 8 means 8/255')

    # 设置 PGD 攻击步数，默认 20 步。
    parser.add_argument('--pgd_steps', default=20, type=int)

    # 设置 APGD 攻击步数，默认 50 步。
    parser.add_argument('--apgd_steps', default=50, type=int)

    # 设置 ASSG-SAPGD 攻击步数，默认 50 步。
    parser.add_argument('--assg_steps', default=50, type=int)

    # 设置 ASSG 方法中的参数 a，默认 0.425。
    parser.add_argument('--assg_a', default=0.425, type=float)

    # 设置 ASSG-SAPGD 中的 relax 参数，默认 1.5。
    parser.add_argument('--relax', default=1.5, type=float)

    # 设置动量或自适应更新相关参数 beta_1。
    parser.add_argument('--beta_1', default=0.9, type=float)

    # 设置动量或自适应更新相关参数 beta_2。
    parser.add_argument('--beta_2', default=0.9, type=float)

    # 设置最多处理多少个 batch，默认只处理 5 个，方便先快速测试。
    parser.add_argument('--max_batches', default=5, type=int,
                        help='Use small number first. Increase after code runs correctly.')

    # 设置经验 overlap 的半宽 gamma，即统计 |U-th| <= gamma 的比例。
    parser.add_argument('--gamma', default=1.0, type=float,
                        help='Gradient-available half-width for empirical overlap: P(|U-th| <= gamma).')

    # 设置每层最多抽样保存多少个膜电位值。
    parser.add_argument('--sample_per_layer', default=20000, type=int,
                        help='Max sampled membrane values saved for each layer/condition.')

    # 设置输出文件夹路径。
    parser.add_argument('--out_dir', default='./figures/assg_mpd_attack', type=str)

    # 设置随机种子，保证实验尽量可复现。
    parser.add_argument('--seed', default=2026, type=int)

    # 解析命令行输入的参数并返回。
    return parser.parse_args()


# 定义设置随机种子的函数。
def set_seed(seed: int):

    # 设置 Python random 的随机种子。
    random.seed(seed)

    # 设置 numpy 的随机种子。
    np.random.seed(seed)

    # 设置 PyTorch CPU 随机种子。
    torch.manual_seed(seed)

    # 如果有 CUDA，则设置所有 GPU 的随机种子。
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 定义获取计算设备的函数。
def get_device(args):

    # 如果有 GPU，并且用户设置了 device_ids，则使用第一个 GPU。
    if torch.cuda.is_available() and len(args.device_ids) > 0:
        return torch.device(f'cuda:{args.device_ids[0]}')

    # 否则使用 CPU。
    return torch.device('cpu')


# 根据数据集名称推断类别数。
def infer_num_classes(dataset: str) -> int:

    # cifar10、svhn、dvsc 都是 10 分类。
    if dataset in ['cifar10', 'svhn', 'dvsc']:
        return 10

    # cifar100 是 100 分类。
    if dataset == 'cifar100':
        return 100

    # 如果传入未知数据集，则报错。
    raise ValueError(f'Unknown dataset: {dataset}')


# 根据字符串 node_type 返回对应的神经元类。
def get_node_class(node_type: str):

    # 如果是 LIF，则返回 MyLIFNode 类。
    if node_type == 'LIF':
        return MyLIFNode

    # 如果是 IF，则返回 MyIFNode 类。
    if node_type == 'IF':
        return MyIFNode

    # 如果是 LIF2，则返回 MyLIFNode2 类。
    if node_type == 'LIF2':
        return MyLIFNode2

    # 如果是 PSN，则返回 PSNode 类。
    if node_type == 'PSN':
        return PSNode

    # 如果神经元类型未知，则报错。
    raise ValueError(f'Unknown node_type: {node_type}')


# 构建模型并加载 checkpoint。
def build_model(args, device):

    # 根据数据集设置类别数，并写入 args。
    args.num_classes = infer_num_classes(args.dataset)

    # 根据参数选择神经元节点类型。
    node = get_node_class(args.node_type)

    # Important: use norm=False loader and put normalization inside model,
    # consistent with evaluate.py in this repository.
    # 这里使用 norm=False，表示数据加载器不做 Normalize，而是把归一化层放进模型内部。
    _, _, dataset_normalization = get_loaders(
        args.data_dir, args.batch_size, dataset=args.dataset, worker=args.worker, norm=False
    )

    # 调用 get_model 构建模型，并把 normalization 传入模型。
    model = get_model(args, device, node, normalization=dataset_normalization)

    # 如果 CUDA 可用且设置了 GPU，则使用 DataParallel 包装模型。
    if torch.cuda.is_available() and len(args.device_ids) > 0:
        model = torch.nn.DataParallel(model, device_ids=args.device_ids)

    # 如果没有 GPU，也用 DataParallel 包一下，方便后面统一用 model.module 访问原模型。
    else:
        model = torch.nn.DataParallel(model)

    # 把模型移动到指定设备。
    model.to(device)

    # 如果 args.pretrain 是一个真实存在的路径，就直接使用它。
    if os.path.exists(args.pretrain):
        ckpt_path = args.pretrain

    # 否则认为它是相对于 ./ckpt/{dataset}/{network}/ 的路径。
    else:
        ckpt_path = os.path.join('./ckpt', args.dataset, args.network, args.pretrain)

    # 如果最终 checkpoint 路径不存在，则直接报错。
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Cannot find checkpoint: {ckpt_path}')

    # 加载 checkpoint 到当前设备。
    state = torch.load(ckpt_path, map_location=device)

    # Support both pure state_dict and resume checkpoints.
    # 如果 checkpoint 是训练恢复格式，并且里面有 model_state_dict，就取出模型权重部分。
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']

    # 把权重加载到模型中，strict=False 表示允许部分键不完全匹配。
    model.load_state_dict(state, strict=False)

    # 设置模型为评估模式，关闭 dropout、BN 更新等训练行为。
    model.eval()

    # 返回构建好的模型。
    return model


# 重置 SNN 神经元状态。
def reset_snn_state(model):

    """Reset neuron states before each independent forward."""

    # 遍历模型中的所有模块。
    for m in model.modules():

        # 如果模块是自定义 SNN 神经元基类的实例。
        if isinstance(m, MyBaseNode):

            # 调用 n_reset() 清空膜电位等状态。
            m.n_reset()


# 把模型输出统一转成 logits。
def logits_from_output(output: torch.Tensor) -> torch.Tensor:

    """Some models output [B,C], some output [B,T,C]. Convert to [B,C]."""

    # 如果输出是三维 [batch, time, class]。
    if output.dim() == 3:

        # 沿时间维度求平均，得到 [batch, class]。
        return output.mean(1)

    # 如果本来就是 [batch, class]，直接返回。
    return output


# 前向传播并得到 logits。
def forward_logits(model, x):

    # 每次独立前向传播前，先重置 SNN 状态。
    reset_snn_state(model)

    # 读取模型原来的 sum_output 设置；如果没有这个属性，默认 True。
    old_sum_output = getattr(model.module, 'sum_output', True)

    # 临时设置为 True，让模型输出汇总后的结果。
    model.module.sum_output = True

    # 输入 x，执行模型前向传播。
    out = model(x)

    # 恢复模型原来的 sum_output 设置。
    model.module.sum_output = old_sum_output

    # 把输出统一转换成 logits 后返回。
    return logits_from_output(out)


# 计算一个 batch 的分类准确率。
def evaluate_batch_acc(model, x, y) -> float:

    # 关闭梯度计算，因为这里只评估，不训练。
    with torch.no_grad():

        # 得到模型 logits。
        logits = forward_logits(model, x)

        # 取预测类别，与真实标签比较，求平均准确率。
        return (logits.argmax(1) == y).float().mean().item()


# 对一个 tensor 拉平后随机采样，转成 numpy 数组。
def sample_flat_tensor(x: torch.Tensor, max_n: int) -> np.ndarray:

    # 先从计算图分离，再拉平成一维，转 float，移动到 CPU。
    x = x.detach().flatten().float().cpu()

    # 如果元素数量超过 max_n，就随机选 max_n 个。
    if x.numel() > max_n:
        idx = torch.randperm(x.numel())[:max_n]
        x = x[idx]

    # 转成 numpy 数组返回。
    return x.numpy()


# 前向传播后收集膜电位分布 MPD。
def collect_mpd_after_forward(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    condition: str,
    gamma: float,
    sample_per_layer: int,
) -> Tuple[List[Dict], Dict[str, np.ndarray], float]:

    """Run one forward pass and collect centered membrane values U-threshold."""

    # 前向传播前重置 SNN 状态。
    reset_snn_state(model)

    # 保存原来的 sum_output 设置。
    old_sum_output = getattr(model.module, 'sum_output', True)

    # 临时设置为 True，使模型输出分类结果。
    model.module.sum_output = True

    # 关闭梯度，因为这里只记录膜电位，不做反向传播。
    with torch.no_grad():

        # 执行前向传播。
        output = model(x)

        # 把输出统一转换成 logits。
        logits = logits_from_output(output)

        # 计算当前 batch 的准确率。
        acc = (logits.argmax(1) == y).float().mean().item()

    # rows 用来保存每一层的统计指标。
    rows: List[Dict] = []

    # samples 用来保存每一层抽样后的膜电位数据。
    samples: Dict[str, np.ndarray] = {}

    # 初始化层编号。
    layer_id = 0

    # 用来收集所有层的采样膜电位。
    all_sampled = []

    # 遍历模型中所有模块，同时拿到模块名和模块对象。
    for module_name, m in model.named_modules():

        # 如果不是 SNN 神经元节点，就跳过。
        if not isinstance(m, MyBaseNode):
            continue

        # 如果该节点没有 mem_collect，或者 mem_collect 是空的，就跳过。
        if not hasattr(m, 'mem_collect') or len(m.mem_collect) == 0:
            continue

        # 取出该层记录的膜电位。
        mem = m.mem_collect

        # 如果 mem 是列表，说明可能按时间步保存了多个 tensor。
        if isinstance(mem, list):

            # 尝试把列表中的膜电位 tensor 沿新维度堆叠起来。
            try:
                mem = torch.stack(mem, dim=0)

            # 如果堆叠失败，说明形状可能不一致，跳过这一层。
            except Exception:
                continue

        # 如果 mem 不是 tensor，就跳过。
        if not torch.is_tensor(mem):
            continue

        # 获取该神经元层的阈值，并放到和 mem 相同的设备上。
        threshold = m.get_thres().detach().to(mem.device)

        # 计算中心化膜电位：U - threshold。
        centered = mem.detach().float() - threshold

        # 拉平成一维，方便统计分布。
        flat = centered.flatten()

        # 如果没有有效元素，就跳过。
        if flat.numel() == 0:
            continue

        # 计算中心化膜电位均值。
        mean = flat.mean().item()

        # 计算标准差，unbiased=False 表示使用总体标准差。
        std = flat.std(unbiased=False).item()

        # 计算绝对值均值，反映膜电位整体离阈值有多远。
        abs_mean = flat.abs().mean().item()

        # 计算经验 overlap：落在 [-gamma, gamma] 区间内的比例。
        omega = ((flat >= -gamma) & (flat <= gamma)).float().mean().item()

        # 计算 5%、50%、95% 分位数，用来描述分布范围。
        p05, p50, p95 = torch.quantile(flat, torch.tensor([0.05, 0.50, 0.95], device=flat.device)).tolist()

        # 从当前层的中心化膜电位中抽样，避免保存数据量过大。
        sampled = sample_flat_tensor(centered, sample_per_layer)

        # 把当前条件和层编号作为 key，保存抽样数据。
        samples[f'{condition}_layer{layer_id:02d}'] = sampled

        # 把当前层采样结果加入 all_sampled。
        all_sampled.append(sampled)

        # 保存当前层的统计指标。
        rows.append({
            'condition': condition,
            'layer_id': layer_id,
            'module_name': module_name,
            'num_values': int(flat.numel()),
            'mean': mean,
            'std': std,
            'abs_mean': abs_mean,
            'omega_empirical': omega,
            'p05': float(p05),
            'p50': float(p50),
            'p95': float(p95),
            'batch_acc': acc,
        })

        # 层编号加 1。
        layer_id += 1

    # 如果至少有一层采样到了膜电位。
    if len(all_sampled) > 0:

        # 把所有层的采样结果拼接起来，保存为 all_layers。
        samples[f'{condition}_all_layers'] = np.concatenate(all_sampled)

    # 恢复模型原来的 sum_output 设置。
    model.module.sum_output = old_sum_output

    # 返回每层统计结果、采样膜电位、当前 batch 准确率。
    return rows, samples, acc


# 根据攻击名称构造对应的攻击器。
def make_attack(model, attack_name: str, args):

    # 把像素尺度 epsilon 转成归一化尺度，例如 8 -> 8/255。
    eps = args.epsilon / 255.0

    # 如果攻击方法是 PGD。
    if attack_name == 'pgd':

        # 设置反向传播方式为 BPTT，替代梯度为 atan，alpha=10。
        model.module.set_backpropagation('bptt', next(model.parameters()).device, alpha=10., SG='atan')

        # 返回 torchattacks 库中的 PGD 攻击器。
        return torchattacks.PGD(model, eps=eps, alpha=2 / 255, steps=args.pgd_steps, random_start=True)

    # 如果攻击方法是 APGD。
    if attack_name == 'apgd':

        # 设置反向传播方式为 BPTT，替代梯度为 atan，alpha=12。
        model.module.set_backpropagation('bptt', next(model.parameters()).device, alpha=12., SG='atan')

        # 返回自定义 My_APGD 攻击器。
        return My_APGD(model, eps=eps, steps=args.apgd_steps, eot_iter=1, verbose=False)

    # 如果攻击方法是 ASSG-SAPGD。
    if attack_name == 'assg-sapgd':

        # ASSG_SAPGD internally switches to ASSG during attack_single_run.
        # 这里先设置为 atan，具体攻击过程中 ASSG_SAPGD 会在内部切换到 ASSG。
        model.module.set_backpropagation('bptt', next(model.parameters()).device, alpha=14., SG='atan')

        # 返回 ASSG_SAPGD 攻击器。
        return ASSG_SAPGD(
            model,
            eps=eps,
            steps=args.assg_steps,
            eot_iter=1,
            verbose=False,
            loss='ce',
            a=args.assg_a,
            relax=args.relax,
            beta_1=args.beta_1,
            beta_2=args.beta_2,
            SG='assg',
        )

    # 如果攻击名称不属于上述三种，则报错。
    raise ValueError(f'Unknown attack: {attack_name}')


# 保存 CSV 文件。
def save_csv(path: str, rows: List[Dict]):

    # 如果没有收集到任何 MPD 行，说明膜电位记录失败，直接报错。
    if len(rows) == 0:
        raise RuntimeError('No MPD rows collected. Check whether MyBaseNode.mem_collect is filled.')

    # 创建输出路径对应的文件夹。
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # 以写入模式打开 CSV 文件，使用 utf-8 编码。
    with open(path, 'w', newline='', encoding='utf-8') as f:

        # 用 rows[0] 的 key 作为 CSV 表头。
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))

        # 写入表头。
        writer.writeheader()

        # 写入所有统计行。
        writer.writerows(rows)


# 主函数。
def main():

    # 读取命令行参数。
    args = get_args()

    # 设置随机种子。
    set_seed(args.seed)

    # 创建输出文件夹。
    os.makedirs(args.out_dir, exist_ok=True)

    # 获取计算设备。
    device = get_device(args)

    # 打印当前使用的设备。
    print(f'[Info] device = {device}')

    # 构建模型并加载预训练权重。
    model = build_model(args, device)

    # 构建测试集数据加载器；这里仍然使用 norm=False。
    _, test_loader, _ = get_loaders(
        args.data_dir, args.batch_size, dataset=args.dataset, worker=args.worker, norm=False
    )

    # 用于保存所有 batch、所有条件、所有层的统计结果。
    all_rows: List[Dict] = []

    # 用于保存所有 batch、所有条件、所有层的采样膜电位。
    all_samples: Dict[str, np.ndarray] = {}

    # 用于保存 clean 图像上的 batch 准确率。
    clean_acc_list = []

    # 用于分别保存三种攻击下的鲁棒准确率。
    attack_acc_lists = {'pgd': [], 'apgd': [], 'assg-sapgd': []}

    # 遍历测试集 batch，并用 tqdm 显示进度条。
    for batch_idx, (x, y) in enumerate(tqdm(test_loader, desc='Batches')):

        # 如果已经达到 max_batches，就提前停止。
        if batch_idx >= args.max_batches:
            break

        # 把输入图片移动到指定设备。
        x = x.to(device)

        # 把标签移动到指定设备。
        y = y.to(device)

        # 1) Clean MPD
        # 先设置替代梯度为 atan，用于 clean 前向记录。
        model.module.set_backpropagation('bptt', device, alpha=12., SG='atan')

        # 对 clean 图像做前向传播，并收集 MPD。
        rows, samples, clean_acc = collect_mpd_after_forward(
            model, x, y, 'clean', args.gamma, args.sample_per_layer
        )

        # 给当前 batch 的每一行统计结果加上 batch_idx。
        for r in rows:
            r['batch_idx'] = batch_idx

        # 把当前 batch 的 clean MPD 统计结果加入总列表。
        all_rows.extend(rows)

        # 遍历当前 batch 的采样结果。
        for k, v in samples.items():

            # 给 key 加上 batch 编号，避免不同 batch 的 key 重名。
            all_samples[f'b{batch_idx:03d}_{k}'] = v

        # 保存当前 batch 的 clean 准确率。
        clean_acc_list.append(clean_acc)

        # 2) Attack MPD
        # 依次执行 PGD、APGD、ASSG-SAPGD 三种攻击。
        for attack_name in ['pgd', 'apgd', 'assg-sapgd']:

            # 根据攻击名称创建攻击器。
            atk = make_attack(model, attack_name, args)

            # 使用攻击器生成对抗样本，并从计算图中分离。
            x_adv = atk(x, y).detach()

            # Record robust accuracy on this adversarial batch.
            # 计算当前对抗样本上的鲁棒准确率。
            adv_acc = evaluate_batch_acc(model, x_adv, y)

            # 保存当前攻击方法的鲁棒准确率。
            attack_acc_lists[attack_name].append(adv_acc)

            # Record MPD of adversarial images under a fixed Atan backward setting.
            # Forward spike behavior is still the same thresholding process.
            # 为了公平比较，记录对抗样本 MPD 时统一用 atan 替代梯度设置。
            model.module.set_backpropagation('bptt', device, alpha=12., SG='atan')

            # 对对抗样本做前向传播，并收集 MPD。
            rows, samples, _ = collect_mpd_after_forward(
                model, x_adv, y, attack_name, args.gamma, args.sample_per_layer
            )

            # 给当前攻击条件下的每一层统计结果补充 batch_idx 和对抗准确率。
            for r in rows:
                r['batch_idx'] = batch_idx
                r['adv_batch_acc'] = adv_acc

            # 把对抗样本 MPD 统计结果加入总列表。
            all_rows.extend(rows)

            # 遍历当前攻击条件下的采样膜电位。
            for k, v in samples.items():

                # 给 key 加上 batch 编号，保存到总采样字典中。
                all_samples[f'b{batch_idx:03d}_{k}'] = v

    # 设置 MPD 统计 CSV 的保存路径。
    summary_csv = os.path.join(args.out_dir, 'mpd_attack_summary.csv')

    # 设置 MPD 采样数据 npz 的保存路径。
    samples_npz = os.path.join(args.out_dir, 'mpd_attack_samples.npz')

    # 把所有统计结果保存为 CSV。
    save_csv(summary_csv, all_rows)

    # 把所有采样膜电位保存为压缩 npz 文件。
    np.savez_compressed(samples_npz, **all_samples)

    # 设置准确率汇总 txt 文件路径。
    acc_path = os.path.join(args.out_dir, 'accuracy_summary.txt')

    # 打开准确率汇总文件并写入结果。
    with open(acc_path, 'w', encoding='utf-8') as f:

        # 写入 clean 样本平均准确率。
        f.write(f'clean_acc_mean = {np.mean(clean_acc_list):.6f}\n')

        # 遍历每种攻击方法及其准确率列表。
        for name, vals in attack_acc_lists.items():

            # 写入该攻击方法下的平均鲁棒准确率。
            f.write(f'{name}_adv_acc_mean = {np.mean(vals):.6f}\n')

            # 写入该攻击方法下的平均攻击成功率，ASR = 1 - robust accuracy。
            f.write(f'{name}_asr_mean = {1 - np.mean(vals):.6f}\n')

    # 打印保存完成提示。
    print('[Done] Saved:')

    # 打印 CSV 文件路径。
    print('  ', summary_csv)

    # 打印 NPZ 文件路径。
    print('  ', samples_npz)

    # 打印准确率汇总文件路径。
    print('  ', acc_path)

    # 提示下一步可以运行画图脚本。
    print('[Next] Run: python -m src.analysis.analyze_assg_mpd_attack  # plot step --in_dir', args.out_dir)


if __name__ == '__main__':
    main()