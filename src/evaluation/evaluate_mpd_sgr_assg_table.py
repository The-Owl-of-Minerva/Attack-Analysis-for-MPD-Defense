"""
Evaluate a trained MPD-SGR model under PGD/APGD/SAPGD/ASSG-SAPGD.（这个版本可以将结果保存到excel里）
# 作用：评估一个已经训练好的 MPD-SGR 模型，在不同攻击方法下的鲁棒性表现。
# 攻击方法包括 PGD、APGD、SAPGD、ASSG-SAPGD。
# 注：这里说“保存到 excel”，实际代码保存的是 CSV 和 Markdown 文件，CSV 可以用 Excel 打开。

这个代码包的核心目的，是训练MPD-SGR防御模型，然后再进行攻防评估
# 说明：更准确地说，这个脚本本身不是训练脚本，而是“加载训练好的 MPD-SGR 权重并进行攻击评估”。

Put this file in the project root.
# 使用方式：把这个文件放在项目根目录下运行。
"""

import argparse
# argparse：用于读取命令行参数，例如 batch_size、dataset、pretrain 等。

import logging
# logging：用于记录日志，可以同时输出到终端和日志文件。

import os
# os：用于处理路径、创建文件夹等。

import sys
# sys：这里主要用于 tqdm 进度条输出到标准输出 sys.stdout。

import csv
# csv：用于把实验结果保存成 CSV 表格。

from datetime import datetime
# datetime：用于记录当前实验运行时间。

import torch
# torch：PyTorch 主库，用于模型加载、张量计算、GPU 调用等。

import torch.nn.functional as F
# F：PyTorch 的函数式接口，这里用 F.cross_entropy 计算交叉熵损失。

import torchattacks
# torchattacks：第三方攻击库，这里使用其中的 PGD 攻击。

from tqdm import tqdm
# tqdm：显示循环进度条。

from src.attacks.attack import SAPGD, ASSG_SAPGD, ASSG_APGD, My_APGD
# 从 attack.py 中导入项目自定义攻击方法。
# SAPGD：Sharpness-Aware PGD。
# ASSG_SAPGD：结合 ASSG 的 SA-PGD。
# ASSG_APGD：结合 ASSG 的 APGD，这里虽然导入了，但本脚本没有实际使用。
# My_APGD：项目自定义 APGD。

from src.framework.dataset import get_loaders
# 从 dataset.py 中导入数据加载函数，用于获取 train_loader/test_loader。

from src.framework.models import get_model
# 从 models.py 中导入模型构建函数。

from src.framework.my_node import MyLIFNode, MyIFNode, MyLIFNode2, PSNode
# 从 my_node.py 中导入不同类型的脉冲神经元节点。
# MyLIFNode：常用 LIF 神经元。
# MyIFNode：IF 神经元。
# MyLIFNode2：另一个版本的 LIF 神经元。
# PSNode：PSN 类型节点。

from src.framework.utils import evaluate_standard
# evaluate_standard：标准干净样本测试函数，用于评估 Clean Accuracy。

logger = logging.getLogger(__name__)
# 创建当前文件对应的 logger。
# 后面 logger.info(...) 会使用这个对象输出日志。


def get_args():
    # 定义命令行参数读取函数。
    # 运行脚本时可以通过 python xxx.py --参数名 参数值 来修改默认设置。

    parser = argparse.ArgumentParser()
    # 创建 argparse 参数解析器。

    parser.add_argument('--batch_size', default=128, type=int)
    # 测试时的 batch size，默认 128。

    parser.add_argument('--data_dir', default='./data', type=str)
    # 数据集存放路径，默认 ./data。

    parser.add_argument('--dataset', default='cifar10', type=str)
    # 数据集名称，默认 cifar10。

    parser.add_argument('--network', default='SEWResNet19C', type=str)
    # 模型网络结构，默认 SEWResNet19C。

    parser.add_argument('--worker', default=4, type=int)
    # DataLoader 使用的子进程数量，默认 4。

    parser.add_argument('--device_ids', default=[0], type=int, nargs='+')
    # 使用哪些 GPU。
    # nargs='+' 表示可以输入多个，例如 --device_ids 0 1。

    parser.add_argument('--pretrain', required=True, type=str, help='path to MPD-SGR weight_c.pth')
    # 预训练权重路径。
    # required=True 表示必须在命令行中提供。
    # 一般应该传入训练好的 MPD-SGR 权重文件，例如 weight_c.pth。

    parser.add_argument('--time_step', default=4, type=int)
    # SNN 时间步长，默认 4。

    parser.add_argument('--node_type', default='LIF', type=str)
    # 神经元类型，默认 LIF。

    parser.add_argument('--encoder', default='dir', type=str)
    # 编码方式，默认 dir。
    # 具体含义取决于模型代码里的实现。

    parser.add_argument('--epsilon', default=8, type=float)
    # 攻击扰动强度 epsilon。
    # 后面会除以 255，所以默认表示 8/255。

    parser.add_argument('--steps', default=100, type=int)
    # 攻击迭代步数，默认 100。

    parser.add_argument('--assg_a', default=0.425, type=float)
    # ASSG 攻击中的参数 a。
    # 这个参数会传给 ASSG_SAPGD。

    parser.add_argument('--relax', default=1.5, type=float)
    # ASSG_SAPGD 中的 relax 参数。

    parser.add_argument('--beta_1', default=0.9, type=float)
    # ASSG_SAPGD 中的 beta_1 参数。

    parser.add_argument('--beta_2', default=0.9, type=float)
    # ASSG_SAPGD 中的 beta_2 参数。

    parser.add_argument('--save_log', default='./logs/mpd_sgr_assg_eval.txt', type=str)
    # 日志保存路径。

    parser.add_argument('--max_batches', default=-1, type=int, help='-1 means full test set')
    # 最大测试 batch 数。
    # -1 表示完整测试集。
    # 如果想快速测试，可以设成 5、10 等。

    parser.add_argument('--save_csv', default='./logs/mpd_sgr_assg_eval_results.csv', type=str,
                        help='CSV file to save evaluation table')
    # CSV 结果表保存路径。

    parser.add_argument('--save_md', default='./logs/mpd_sgr_assg_eval_results.md', type=str,
                        help='Markdown table file to save evaluation table')
    # Markdown 结果表保存路径。

    return parser.parse_args()
    # 解析命令行参数，并返回 args 对象。


def infer_num_classes(dataset: str) -> int:
    # 根据数据集名称推断分类类别数。

    if dataset in ['cifar10', 'svhn', 'dvsc']:
        return 10
        # CIFAR-10、SVHN、CIFAR10-DVS 都是 10 类。

    if dataset == 'cifar100':
        return 100
        # CIFAR-100 是 100 类。

    if dataset == 'tiny':
        return 200
        # Tiny-ImageNet 通常是 200 类。

    raise ValueError(dataset)
    # 如果传入未知数据集，就报错。


def get_device(args):
    # 判断当前使用 GPU 还是 CPU。

    if torch.cuda.is_available() and len(args.device_ids) > 0:
        return torch.device(f'cuda:{args.device_ids[0]}')
        # 如果 CUDA 可用，并且指定了 GPU，就使用第一个 GPU。
        # 例如 args.device_ids[0] = 0，则使用 cuda:0。

    args.device_ids = []
    # 如果没有 GPU，就清空 device_ids。

    return torch.device('cpu')
    # 返回 CPU 设备。


def build_node(args):
    # 根据 args.node_type 选择神经元节点类型。

    if args.node_type == 'PSN':
        return PSNode
        # 使用 PSNode。

    if args.node_type == 'IF':
        return MyIFNode
        # 使用 IF 神经元。

    if args.node_type == 'LIF2':
        return MyLIFNode2
        # 使用第二版 LIF 神经元。

    return MyLIFNode
    # 默认使用 MyLIFNode。


def evaluate_attack_limited(model, test_loader, device, atk, atk_name, max_batches=-1):
    # 在给定攻击 atk 下评估模型鲁棒性。
    # limited 表示可以通过 max_batches 限制只测试一部分 batch。

    test_loss = 0.0
    # 累计测试损失。

    test_acc = 0
    # 累计预测正确样本数。

    n = 0
    # 累计测试样本数。

    model.eval()
    # 设置模型为评估模式。
    # 关闭 dropout、BN 更新等训练行为。

    model.module.sum_output = True
    # 对 DataParallel 包裹后的原模型设置 sum_output=True。
    # 在 SNN 中通常表示对多个时间步输出进行求和，用于分类。

    total_batches = len(test_loader) if max_batches < 0 else min(len(test_loader), max_batches)
    # 确定实际要测试多少个 batch。
    # 如果 max_batches < 0，则测试完整 test_loader。
    # 否则只测试 max_batches 个 batch，但不能超过 test_loader 总长度。

    iterator = iter(test_loader)
    # 把 test_loader 转成迭代器，后面手动 next(iterator)。

    pbar = tqdm(range(total_batches), file=sys.stdout, ncols=90, desc=atk_name)
    # 创建进度条。
    # desc=atk_name 表示进度条前显示当前攻击名称。

    for _ in pbar:
        # 循环测试每个 batch。

        X, y = next(iterator)
        # 取出一个 batch 的图像 X 和标签 y。

        X, y = X.to(device), y.to(device)
        # 把图像和标签移动到 GPU 或 CPU。

        X_adv = atk(X, y)
        # 使用攻击方法 atk 生成对抗样本 X_adv。

        model.module.sum_output = True
        # 再次确保模型输出为时间步求和结果。

        with torch.no_grad():
            # 关闭梯度计算。
            # 注意：攻击生成 X_adv 时需要梯度，但生成之后评估准确率时不需要梯度。

            output = model(X_adv)
            # 模型对对抗样本进行前向传播，得到分类输出。

            loss = F.cross_entropy(output, y)
            # 计算交叉熵损失。

            test_loss += loss.item() * y.size(0)
            # 累加总损失。
            # loss.item() 是 batch 平均损失，所以乘以 batch 样本数。

            test_acc += (output.max(1)[1] == y).sum().item()
            # output.max(1)[1] 取每个样本预测类别。
            # 与真实标签 y 比较，统计预测正确数量。

            n += y.size(0)
            # 累加样本数量。

            pbar.set_postfix(acc=test_acc / max(n, 1))
            # 在进度条后显示当前累计准确率。
            # max(n,1) 防止除以 0。

    acc = test_acc / max(n, 1)
    # 计算最终准确率。

    loss = test_loss / max(n, 1)
    # 计算最终平均损失。

    asr = 1 - acc
    # 计算攻击成功率 ASR。
    # 对无目标攻击来说，攻击成功率通常可以近似看成 1 - 鲁棒准确率。

    logger.info('%s: loss=%.4f acc=%.4f ASR=%.4f n=%d', atk_name, loss, acc, asr, n)
    # 把当前攻击结果写入日志。

    model.zero_grad()
    # 清空模型梯度，防止残留梯度影响后续攻击。

    model.module.sum_output = False
    # 评估结束后关闭 sum_output。

    return {'attack': atk_name, 'loss': loss, 'acc': acc, 'asr': asr, 'n': n}
    # 返回当前攻击的结果字典。


def save_result_tables(results, args):
    """Save results as CSV and Markdown table."""
    # 保存实验结果表格。
    # 同时保存成 CSV 和 Markdown 两种格式。

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)
    # 创建 CSV 文件所在文件夹。
    # exist_ok=True 表示如果文件夹已存在，不报错。

    os.makedirs(os.path.dirname(args.save_md), exist_ok=True)
    # 创建 Markdown 文件所在文件夹。

    fieldnames = [
        'time', 'dataset', 'network', 'pretrain', 'epsilon', 'steps', 'max_batches',
        'attack', 'loss', 'acc', 'robust_acc_percent', 'asr', 'asr_percent', 'n'
    ]
    # 定义 CSV 表格的列名。

    rows = []
    # 用于保存每一行结果。

    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    # 获取当前时间，作为本次实验时间戳。

    for r in results:
        # 遍历每一种攻击的结果。

        rows.append({
            'time': now,
            # 实验时间。

            'dataset': args.dataset,
            # 数据集名称。

            'network': args.network,
            # 网络结构名称。

            'pretrain': args.pretrain,
            # 使用的权重路径。

            'epsilon': args.epsilon,
            # 攻击扰动强度，注意表里写的是 8，实际攻击里是 8/255。

            'steps': args.steps,
            # 攻击步数。

            'max_batches': args.max_batches,
            # 测试 batch 限制。

            'attack': r['attack'],
            # 攻击名称。

            'loss': f"{r['loss']:.6f}",
            # 损失，保留 6 位小数。

            'acc': f"{r['acc']:.6f}",
            # 准确率，保留 6 位小数。

            'robust_acc_percent': f"{100 * r['acc']:.2f}%" if r['attack'] != 'Clean' else f"{100 * r['acc']:.2f}%",
            # 鲁棒准确率百分比。
            # 这里 Clean 和攻击情况写法其实一样。
            # Clean 对应干净准确率；攻击对应鲁棒准确率。

            'asr': '' if r['attack'] == 'Clean' else f"{r['asr']:.6f}",
            # 攻击成功率。
            # Clean 样本没有攻击成功率，所以填空。

            'asr_percent': '' if r['attack'] == 'Clean' else f"{100 * r['asr']:.2f}%",
            # 攻击成功率百分比。
            # Clean 样本填空。

            'n': r['n'],
            # 测试样本数。
        })

    # CSV: append if existing, write header if new
    # CSV 保存逻辑：
    # 如果文件已存在，就追加新结果；
    # 如果文件不存在，就先写表头。

    write_header = not os.path.exists(args.save_csv)
    # 判断是否需要写表头。

    with open(args.save_csv, 'a', newline='', encoding='utf-8-sig') as f:
        # 以追加模式打开 CSV 文件。
        # utf-8-sig 可以让 Excel 更好识别中文/编码。

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        # 创建字典格式 CSV 写入器。

        if write_header:
            writer.writeheader()
            # 如果是新文件，先写入表头。

        writer.writerows(rows)
        # 写入所有结果行。

    # Markdown: overwrite latest run table
    # Markdown 保存逻辑：
    # 每次覆盖旧文件，只保留最近一次运行的结果表。

    lines = []
    # 保存 Markdown 文件的每一行内容。

    lines.append(f"# MPD-SGR Attack Evaluation Results\n")
    # Markdown 一级标题。

    lines.append(f"- time: {now}\n")
    # 写入实验时间。

    lines.append(f"- dataset: {args.dataset}\n")
    # 写入数据集。

    lines.append(f"- network: {args.network}\n")
    # 写入网络结构。

    lines.append(f"- pretrain: `{args.pretrain}`\n")
    # 写入权重路径。

    lines.append(f"- epsilon: {args.epsilon}/255\n")
    # 写入 epsilon。
    # 这里明确展示成 epsilon/255。

    lines.append(f"- steps: {args.steps}\n")
    # 写入攻击步数。

    lines.append(f"- max_batches: {args.max_batches}\n")
    # 写入测试 batch 限制。

    lines.append("\n")
    # 空行。

    lines.append("| Attack | Loss | Accuracy / Robust Acc | ASR | n |\n")
    # Markdown 表格表头。

    lines.append("|---|---:|---:|---:|---:|\n")
    # Markdown 表格对齐格式。
    # ---: 表示右对齐。

    for r in rows:
        # 遍历每一行结果，写入 Markdown 表格。

        asr_display = r['asr_percent'] if r['asr_percent'] else '-'
        # 如果有 ASR，就显示 ASR 百分比；
        # 如果是 Clean，没有 ASR，则显示 -。

        lines.append(f"| {r['attack']} | {r['loss']} | {r['robust_acc_percent']} | {asr_display} | {r['n']} |\n")
        # 写入一行 Markdown 表格。

    with open(args.save_md, 'w', encoding='utf-8') as f:
        # 以写入模式打开 Markdown 文件。
        # 每次会覆盖旧文件。

        f.writelines(lines)
        # 写入所有 Markdown 内容。

    logger.info('Saved CSV table to: %s', args.save_csv)
    # 日志记录 CSV 保存位置。

    logger.info('Saved Markdown table to: %s', args.save_md)
    # 日志记录 Markdown 保存位置。

    print('\n===== Evaluation Table =====')
    # 在终端打印结果表开始标记。

    print('| Attack | Loss | Accuracy / Robust Acc | ASR | n |')
    # 打印表头。

    print('|---|---:|---:|---:|---:|')
    # 打印 Markdown 表格格式。

    for r in rows:
        # 遍历每一行结果。

        asr_display = r['asr_percent'] if r['asr_percent'] else '-'
        # 处理 ASR 显示。

        print(f"| {r['attack']} | {r['loss']} | {r['robust_acc_percent']} | {asr_display} | {r['n']} |")
        # 在终端打印每个攻击方法的结果。

    print('============================\n')
    # 打印结果表结束标记。


def main():
    # 主函数。
    # 整个脚本从这里开始执行核心逻辑。

    args = get_args()
    # 读取命令行参数。

    device = get_device(args)
    # 判断使用 GPU 还是 CPU。

    args.num_classes = infer_num_classes(args.dataset)
    # 根据数据集自动设置分类类别数。
    # get_model 可能会用到 args.num_classes。

    os.makedirs(os.path.dirname(args.save_log), exist_ok=True)
    # 创建日志文件所在文件夹。

    handlers = [logging.FileHandler(args.save_log, mode='a+'), logging.StreamHandler()]
    # 设置两个日志输出位置：
    # 1. FileHandler：写入日志文件；
    # 2. StreamHandler：输出到终端。

    logging.basicConfig(format='[%(asctime)s] - %(message)s', datefmt='%Y/%m/%d %H:%M:%S', level=logging.INFO, handlers=handlers)
    # 配置 logging 格式。
    # 输出格式类似：[2026/06/05 12:00:00] - message。

    logger.info(args)
    # 记录当前所有参数。

    logger.info('Device: %s', device)
    # 记录当前使用设备。

    _, test_loader, dataset_normalization = get_loaders(args.data_dir, args.batch_size, dataset=args.dataset, worker=args.worker, norm=False)
    # 加载数据。
    # 返回值通常是 train_loader, test_loader, dataset_normalization。
    # 这里第一个 train_loader 用 _ 忽略。
    # norm=False 表示这里数据本身不在 transform 中 normalize，可能交给模型内部 normalization 处理。

    model = get_model(args, device, build_node(args), normalization=dataset_normalization)
    # 构建模型。
    # build_node(args) 决定使用哪种 SNN 神经元。
    # normalization=dataset_normalization 把归一化模块传入模型。

    if torch.cuda.is_available() and len(args.device_ids) > 0:
        # 如果有 GPU 并且指定了 GPU ID。

        model = torch.nn.DataParallel(model, device_ids=args.device_ids)
        # 使用 DataParallel 包装模型，支持多 GPU。
        # 即使只有一个 GPU，也会被包装成 DataParallel。

    else:
        # 如果没有 GPU。

        model = torch.nn.DataParallel(model)
        # 在 CPU 上也包装 DataParallel。
        # 这样后面可以统一使用 model.module 访问原模型。

    model.to(device)
    # 把模型移动到目标设备。

    state = torch.load(args.pretrain, map_location=device, weights_only=True)
    # 加载预训练权重。
    # map_location=device 表示把权重加载到当前设备。
    # weights_only=True 表示只加载权重内容，避免加载其他对象。
    # 注意：旧版本 PyTorch 可能不支持 weights_only=True。

    model.load_state_dict(state, strict=False)
    # 把权重加载进模型。
    # strict=False 表示允许权重文件和模型结构之间有部分 key 不完全匹配。
    # 好处是更宽松；风险是有些层可能没有真正加载成功。

    model.eval()
    # 设置模型为评估模式。

    results = []
    # 用列表保存所有评估结果。

    clean_loss, clean_acc = evaluate_standard(test_loader, model, device)
    # 在干净测试集上评估模型。
    # 得到 clean loss 和 clean accuracy。

    logger.info('Clean: loss=%.4f acc=%.4f', clean_loss, clean_acc)
    # 记录干净样本结果。

    clean_n = len(test_loader.dataset) if args.max_batches < 0 else min(len(test_loader.dataset), args.max_batches * args.batch_size)
    # 计算 Clean 结果对应的样本数量。
    # 如果 max_batches < 0，就是整个测试集。
    # 如果 max_batches >= 0，就是 max_batches * batch_size。
    # 注意：这里 evaluate_standard 实际上始终评估完整 test_loader，
    # 所以如果 max_batches != -1，这里的 clean_n 和 clean_acc 对应范围可能不完全一致。

    results.append({'attack': 'Clean', 'loss': clean_loss, 'acc': clean_acc, 'asr': 0.0, 'n': clean_n})
    # 把 Clean 结果加入结果列表。
    # Clean 没有攻击，所以 ASR 设为 0。

    # 1. Standard PGD from torchattacks, fixed atan backprop.
    # 第 1 个攻击：torchattacks 库里的标准 PGD。
    # 使用固定 atan surrogate gradient 进行反向传播。

    model.module.set_backpropagation('bptt', device, alpha=12, SG='atan')
    # 设置模型反向传播方式。
    # 'bptt' 表示使用 BPTT。
    # alpha=12 是 atan surrogate gradient 的形状参数。
    # SG='atan' 表示使用 atan 代理梯度。

    atk = torchattacks.PGD(model, eps=args.epsilon / 255, alpha=2 / 255, steps=min(args.steps, 40), random_start=True)
    # 创建 PGD 攻击器。
    # eps=args.epsilon/255，默认是 8/255。
    # alpha=2/255 是每一步攻击步长。
    # steps=min(args.steps, 40)：PGD 最多用 40 步。
    # random_start=True 表示从 epsilon 球内随机初始化。

    results.append(evaluate_attack_limited(model, test_loader, device, atk, 'PGD-atan', args.max_batches))
    # 评估 PGD-atan 攻击下的鲁棒准确率，并把结果加入 results。

    # 2. APGD, fixed atan backprop.
    # 第 2 个攻击：APGD。
    # 仍然使用固定 atan 代理梯度。

    model.module.set_backpropagation('bptt', device, alpha=12, SG='atan')
    # 设置反向传播代理梯度为 atan，alpha=12。

    atk = My_APGD(model, eps=args.epsilon / 255, steps=args.steps, eot_iter=1, verbose=False)
    # 创建自定义 APGD 攻击器。
    # eps 默认 8/255。
    # steps 默认 100。
    # eot_iter=1 表示不进行多次 EOT 平均。
    # verbose=False 表示不打印攻击内部细节。

    results.append(evaluate_attack_limited(model, test_loader, device, atk, 'APGD-atan', args.max_batches))
    # 评估 APGD-atan。

    # 3. SA-PGD, fixed atan backprop.
    # 第 3 个攻击：SA-PGD。
    # SA 通常指 sharpness-aware，即考虑损失曲面锐度。
    # 仍然使用 atan 代理梯度。

    model.module.set_backpropagation('bptt', device, alpha=16, SG='atan')
    # 设置 atan 代理梯度。
    # 这里 alpha 改成 16，说明代理梯度曲线更尖锐。

    atk = SAPGD(model, eps=args.epsilon / 255, steps=args.steps, eot_iter=1, verbose=False, loss='ce')
    # 创建 SAPGD 攻击器。
    # loss='ce' 表示使用交叉熵损失作为攻击目标。

    results.append(evaluate_attack_limited(model, test_loader, device, atk, 'SAPGD-atan', args.max_batches))
    # 评估 SAPGD-atan。

    # 4. ASSG + SA-PGD: the main test.
    # 第 4 个攻击：ASSG + SA-PGD。
    # 这是这个脚本最核心的攻击测试。

    model.module.set_backpropagation('bptt', device, alpha=14, SG='atan')
    # 先设置模型反向传播为 atan。
    # 注意：后面的 ASSG_SAPGD 内部又传入 SG='assg'。
    # 具体最终攻击如何切换 surrogate，需要看 attack.py 里的 ASSG_SAPGD 实现。

    atk = ASSG_SAPGD(
        model,
        # 被攻击模型。

        eps=args.epsilon / 255,
        # 最大扰动范围，默认 8/255。

        steps=args.steps,
        # 攻击迭代步数，默认 100。

        eot_iter=1,
        # EOT 次数，默认 1。

        verbose=False,
        # 不显示详细攻击过程。

        loss='ce',
        # 使用交叉熵损失。

        a=args.assg_a,
        # ASSG 参数 a，默认 0.425。

        relax=args.relax,
        # ASSG/SAPGD 中的 relax 参数，默认 1.5。

        beta_1=args.beta_1,
        # beta_1 参数，默认 0.9。

        beta_2=args.beta_2,
        # beta_2 参数，默认 0.9。

        SG='assg',
        # 指定攻击中使用 ASSG surrogate gradient。
    )

    results.append(evaluate_attack_limited(model, test_loader, device, atk, f'ASSG-SAPGD-a{args.assg_a}', args.max_batches))
    # 评估 ASSG-SAPGD 攻击，并把 a 参数写入攻击名称中。

    save_result_tables(results, args)
    # 保存所有结果到 CSV 和 Markdown，同时在终端打印表格。


if __name__ == '__main__':
    main()
