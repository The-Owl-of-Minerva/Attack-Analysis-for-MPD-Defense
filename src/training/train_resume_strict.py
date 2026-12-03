#这个脚本里面没有MPD，不要看这个

import argparse  # 导入 argparse，用于读取命令行参数
import copy  # 导入 copy，用于对象复制
import logging  # 导入 logging，用于记录训练日志
import os  # 导入 os，用于处理文件路径和文件夹
import time  # 导入 time，用于统计训练耗时

import torch  # 导入 PyTorch 主库

from src.evaluation.evaluate import evaluate_attack  # 从 evaluate.py 导入对抗攻击评估函数
import torchattacks  # 导入 torchattacks 攻击库
from src.framework.my_node import *  # 从 my_node.py 导入所有自定义脉冲神经元和代理梯度相关内容
from src.framework.vggsnn import VGG_SNN  # 导入 VGG_SNN 模型
from src.framework.sew_resnet import BasicBlock, SEWResNetCifar, SEWResNet  # 导入 SEWResNet 相关模块

from src.framework.utils import *  # 从 utils.py 导入工具函数，例如攻击、评估、归一化参数等
from src.framework.dataset import get_loaders  # 从 dataset.py 导入数据加载函数
from braincog.model_zoo.base_module import *  # 导入 BrainCog 基础模块
from src.framework.models import get_model  # 从 models.py 导入模型构建函数
logger = logging.getLogger(__name__)  # 创建当前文件对应的日志记录器


def get_args():  # 定义函数：读取并返回命令行参数
    parser = argparse.ArgumentParser()  # 创建参数解析器
    parser.add_argument('--batch_size', default=256, type=int)  # 设置 batch size，默认 256
    parser.add_argument('--data_dir', default='/mnt/data/datasets', type=str)  # 设置数据集路径
    parser.add_argument('--dataset', default='cifar10', type=str)  # 设置数据集名称，默认 cifar10
    parser.add_argument('--network', default='SEWResNet19C', type=str)  # 设置网络结构名称
    parser.add_argument('--epochs', default=100, type=int)  # 设置训练总轮数
    # parser.add_argument('--device', default='cuda:3', type=str)  # 原来的单 GPU 设备参数，现在被注释掉了
    parser.add_argument('--device_ids', default=[3], type=int, nargs='+',  # 设置使用哪些 GPU 编号，可以输入多个
                        help="List of GPU ids to use for training (e.g., --device_ids 3 4 5)")  # 参数说明：例如使用 3、4、5 号 GPU
    parser.add_argument('--worker', default=4, type=int)  # 设置 DataLoader 使用的线程数
    parser.add_argument('--lr_schedule', default='cosine', choices=['cyclic', 'multistep', 'cosine'])  # 设置学习率调整策略
    parser.add_argument('--lr_min', default=0., type=float)  # 设置最小学习率
    parser.add_argument('--lr_max', default=0.1, type=float)  # 设置最大学习率，也就是初始主学习率
    parser.add_argument('--weight_decay', default=1e-4, type=float)  # 设置权重衰减，用于正则化
    parser.add_argument('--momentum', default=0.9, type=float)  # 设置 SGD 动量
    parser.add_argument('--eps', default=8, type=float)  # 设置攻击扰动大小，像素尺度下默认 8/255
    parser.add_argument('--alpha', default=4, type=float, help='Step size')  # 设置 PGD 每一步攻击步长
    parser.add_argument('--save_dir', default='ckpt', type=str, help='Output directory')  # 设置实验结果保存目录
    parser.add_argument('--seed', default=3142, type=int, help='Random seed')  # 设置随机种子

    parser.add_argument('--pgd_iters', default=1, type=int, help='Attack iterations')  # 设置 PGD 攻击迭代次数
    parser.add_argument('--restarts', default=1, type=int)  # 设置攻击重启次数

    parser.add_argument('--pretrain', default=None, type=str, help='path to load the pretrained model')  # 设置预训练模型路径
    parser.add_argument('--resume', default=None, type=str,  # 设置断点续训 checkpoint 路径
                        help="path to resume checkpoint. Use 'auto' to load checkpoint_latest.pth from save_dir")  # 参数说明：auto 表示自动加载最新 checkpoint

    parser.add_argument('--beta', default=0.1, type=float)  # 设置鲁棒损失中的 beta 系数
    parser.add_argument('--reg', default=0.004, type=float)  # 设置 RAT 正则项强度
    parser.add_argument('--lamb', default=0.001, type=float)  # 设置 TET_loss 中的 lamb 参数
    parser.add_argument('--adv_training', action='store_true',  # 是否开启对抗训练
                        help='if adv training')  # 参数说明：如果添加该参数，就启用对抗训练
    parser.add_argument('--time_step', default=8, type=int)  # 设置 SNN 时间步数量
    parser.add_argument('--Robust_Loss', default='AT', type=str)  # 设置鲁棒训练损失类型，例如 AT、TRADES、SR
    parser.add_argument('--encoder', default='dir', type=str)  # 设置编码方式
    parser.add_argument('--means', default=1.0, type=float, metavar='N',  # 设置 TET_loss 中的均值参数
                        help='make all the potential increment around the means (default: 1.0)')  # 参数说明：让膜电位增量靠近指定均值
    parser.add_argument('--node_type', default='LIF', type=str)  # 设置神经元类型，默认 LIF
    parser.add_argument('--RAT', action='store_true', help='if use different norm for different layers')  # 是否启用 RAT 正则化

    return parser.parse_args()  # 解析命令行参数并返回 args


def main():  # 定义主函数，训练和测试流程从这里开始
    args = get_args()  # 获取命令行参数
    device = torch.device(f'cuda:{args.device_ids[0]}')  # 使用 device_ids 中的第一张 GPU 作为主设备
    # torch.cuda.set_device(device)  # 原本用于手动设置 CUDA 设备，现在被注释掉了
    args.num_classes = 10  # 先默认设置类别数为 10
    if args.dataset == 'cifar10' or args.dataset == 'svhn':  # 如果数据集是 CIFAR10 或 SVHN
        args.num_classes = 10  # 设置类别数为 10
    elif args.dataset == 'cifar100':  # 如果数据集是 CIFAR100
        args.num_classes = 100  # 设置类别数为 100
    elif args.dataset == 'tiny':  # 如果数据集是 Tiny ImageNet
        args.num_classes = 200  # 设置类别数为 200
    if args.dataset == 'cifar10' or args.dataset == 'cifar100':  # 如果数据集是 CIFAR10 或 CIFAR100
        mu, std, upper_limit, lower_limit = get_norm_stat(cifar10_mean, cifar10_std)  # 使用 CIFAR10 的均值和标准差计算归一化参数与上下界
    elif args.dataset == 'svhn':  # 如果数据集是 SVHN
        mu, std, upper_limit, lower_limit = get_norm_stat(svhn_mean, svhn_std)  # 使用 SVHN 的均值和标准差计算归一化参数与上下界
    elif args.dataset == 'tiny':  # 如果数据集是 Tiny ImageNet
        mu, std, upper_limit, lower_limit = get_norm_stat(tiny_mean, tiny_std)  # 使用 Tiny ImageNet 的均值和标准差计算归一化参数与上下界
    elif args.dataset == 'dvsc':  # 如果数据集是 DVSC / CIFAR10-DVS
        mu, std, upper_limit, lower_limit = get_norm_stat_dvs()  # 使用 DVS 数据专用的归一化参数与上下界
    path = os.path.join('./ckpt', args.dataset, args.network)  # 构造 checkpoint 根目录
    args.save_dir = os.path.join(path, args.save_dir)  # 构造最终保存目录

    if not os.path.exists(args.save_dir):  # 如果保存目录不存在
        os.makedirs(args.save_dir)  # 创建保存目录
    logfile = os.path.join(args.save_dir, 'output.log')  # 设置日志文件路径
    # 断点续训时不要删除旧日志；新日志会继续追加到 output.log 后面  # 说明 resume 时保留旧日志
    if os.path.exists(logfile) and args.resume is None:  # 如果日志文件存在，并且不是断点续训
        os.remove(logfile)  # 删除旧日志，重新开始记录

    handlers = [logging.FileHandler(logfile, mode='a+'),  # 设置日志输出到文件，并以追加模式写入
                logging.StreamHandler()]  # 设置日志同时输出到控制台

    logging.basicConfig(  # 配置日志系统
        format='[%(asctime)s] - %(message)s',  # 设置日志输出格式
        datefmt='%Y/%m/%d %H:%M:%S',  # 设置日志中的时间格式
        level=logging.INFO,  # 设置日志等级为 INFO
        handlers=handlers)  # 设置日志输出位置
    logger.info(args)  # 输出当前训练参数

    np.random.seed(args.seed)  # 固定 NumPy 随机种子
    torch.manual_seed(args.seed)  # 固定 PyTorch CPU 随机种子
    torch.cuda.manual_seed(args.seed)  # 固定 PyTorch GPU 随机种子

    # get data loader  # 获取数据加载器
    train_loader, test_loader, dataset_normalization = get_loaders(args.data_dir, args.batch_size, dataset=args.dataset,  # 加载带归一化的训练集和测试集
                                                                   worker=args.worker)  # 设置数据加载线程数
    if args.dataset == 'dvsc':  # 如果数据集是 DVS 类型
        train_loader_e, test_loader_e, dataset_normalization_e = train_loader, test_loader, dataset_normalization  # 评估用数据加载器直接复用原来的
    else:  # 如果不是 DVS 数据集
        train_loader_e, test_loader_e, dataset_normalization_e = get_loaders(args.data_dir, args.batch_size, dataset=args.dataset,  # 重新加载一份评估用数据
                                                                   worker=args.worker, norm=False)  # norm=False 表示这里不做归一化，后面交给模型内部 normalize 处理

    # adv training attack setting  # 设置对抗训练攻击参数
    alpha = ((args.alpha / 255.) / std).to(device)  # 将 PGD 步长从像素尺度转换到归一化尺度，并放到 GPU 上
    eps = ((args.eps / 255.) / std).to(device)  # 将攻击半径从像素尺度转换到归一化尺度，并放到 GPU 上

    node = MyLIFNode  # 默认使用 MyLIFNode 神经元
    if args.node_type == 'PSN':  # 如果指定神经元类型为 PSN
        node = PSNode  # 使用 PSNode
    elif args.node_type == 'IF':  # 如果指定神经元类型为 IF
        node = MyIFNode  # 使用 MyIFNode
    elif args.node_type == 'LIF2':  # 如果指定神经元类型为 LIF2
        node = MyLIFNode2  # 使用 MyLIFNode2
    model = get_model(args, device, node, normalization=None)  # 根据参数、设备和神经元类型构建模型
    model = torch.nn.DataParallel(model, device_ids=args.device_ids)  # 使用 DataParallel 多 GPU 包装模型
    model.to(device)  # 将模型移动到指定 GPU
    if args.node_type == 'PSN':  # 如果使用的是 PSN 神经元
        model.module.set_backpropagation('bptt', device, alpha=4., SG='atan')  # 设置 PSN 的反向传播方式和 atan 代理梯度

    opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=0.9, weight_decay=args.weight_decay)  # 创建 SGD 优化器

    if args.dataset == 'dvsc':  # 如果数据集是 DVS 类型
        dataset_normalization_e = None  # DVS 评估时不额外使用 normalize 模块
    else:  # 如果不是 DVS 数据集
        dataset_normalization_e = dataset_normalization_e.to(device)  # 将评估用归一化模块移动到 GPU
    criterion = nn.CrossEntropyLoss().to(device)  # 创建交叉熵损失函数，并移动到 GPU

    if args.lr_schedule == 'cyclic':  # 如果使用循环学习率
        lr_steps = args.epochs  # 学习率调度总步数设置为 epoch 数
        scheduler = torch.optim.lr_scheduler.CyclicLR(opt, base_lr=args.lr_min, max_lr=args.lr_max,  # 创建 CyclicLR 调度器
                                                      step_size_up=lr_steps / 2, step_size_down=lr_steps / 2)  # 前半程升学习率，后半程降学习率
    elif args.lr_schedule == 'multistep':  # 如果使用多阶段学习率衰减
        lr_steps = args.epochs  # 学习率调度总步数设置为 epoch 数
        scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[lr_steps / 2, lr_steps * 3 / 4], gamma=0.1)  # 在 1/2 和 3/4 epoch 处衰减学习率
    elif args.lr_schedule == 'cosine':  # 如果使用余弦退火学习率
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)  # 创建余弦退火调度器

    best_pgd_acc = 0  # 初始化历史最佳 PGD 鲁棒准确率
    best_clean_acc = 0  # 初始化历史最佳干净样本准确率
    test_acc_best_pgd = 0  # 初始化最佳 PGD 模型对应的干净准确率
    start_epoch = 0  # 初始化起始 epoch，默认从 0 开始

    # =========================  # 分隔线：严格断点续训部分开始
    # Strict resume checkpoint  # 严格断点续训 checkpoint
    # =========================  # 分隔线：严格断点续训部分结束
    resume_path = None  # 初始化续训 checkpoint 路径
    if args.resume is not None:  # 如果用户指定了 resume 参数
        if str(args.resume).lower() == 'auto':  # 如果 resume 参数是 auto
            resume_path = os.path.join(args.save_dir, 'checkpoint_latest.pth')  # 自动使用保存目录中的 checkpoint_latest.pth
        else:  # 如果 resume 不是 auto
            resume_path = args.resume  # 使用用户手动指定的 checkpoint 路径

    if resume_path is not None:  # 如果需要从 checkpoint 恢复训练
        if not os.path.exists(resume_path):  # 如果 checkpoint 文件不存在
            raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')  # 抛出文件不存在错误

        logger.info('==> Resuming from checkpoint: %s', resume_path)  # 记录正在恢复的 checkpoint 路径
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)  # 加载 checkpoint 文件

        model.load_state_dict(checkpoint['model_state_dict'])  # 恢复模型参数
        opt.load_state_dict(checkpoint['optimizer_state_dict'])  # 恢复优化器状态

        if 'scheduler_state_dict' in checkpoint:  # 如果 checkpoint 中保存了学习率调度器状态
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])  # 恢复学习率调度器状态

        start_epoch = checkpoint['epoch'] + 1  # 从上次保存 epoch 的下一轮继续训练
        best_clean_acc = checkpoint.get('best_clean_acc', best_clean_acc)  # 恢复历史最佳干净准确率
        best_pgd_acc = checkpoint.get('best_pgd_acc', best_pgd_acc)  # 恢复历史最佳 PGD 鲁棒准确率
        test_acc_best_pgd = checkpoint.get('test_acc_best_pgd', test_acc_best_pgd)  # 恢复最佳 PGD 模型对应的干净准确率

        logger.info('==> Resume success. Previous epoch: %d. Start from epoch: %d',  # 记录恢复成功信息
                    checkpoint['epoch'], start_epoch)  # 输出上次 epoch 和本次开始 epoch

    # Start training  # 开始训练
    start_train_time = time.time()  # 记录训练开始时间
    for epoch in range(start_epoch, args.epochs):  # 从 start_epoch 训练到 args.epochs - 1
        logging.info('epoch %d lr %e', epoch, scheduler.get_lr()[0])  # 输出当前 epoch 和当前学习率
        train_loss = 0  # 初始化当前 epoch 的训练损失
        train_acc = 0  # 初始化当前 epoch 的训练正确样本数
        train_n = 0  # 初始化当前 epoch 已处理样本数
        model.train()  # 将模型切换到训练模式

        for i, (X, y) in enumerate(train_loader):  # 遍历训练集中的每一个 batch
            _iters = epoch * len(train_loader) + i  # 计算当前全局迭代步数
            X, y = X.to(device), y.to(device)  # 将输入图像和标签移动到 GPU

            if args.adv_training:  # 如果开启对抗训练
                # init delta  # 初始化对抗扰动
                delta = PGD_AT(model, X, y, eps, alpha, args.pgd_iters, lower_limit, upper_limit, device)  # 使用 PGD_AT 生成对抗扰动
                X_adv = X + delta  # 将扰动加到原图上，得到对抗样本
            else:  # 如果不开启对抗训练
                X_adv = X  # 直接使用原始图像训练

            if args.Robust_Loss == 'TRADES':  # 如果鲁棒损失类型是 TRADES
                v = PGD_TR(model, X, y, eps, alpha, args.pgd_iters, lower_limit, upper_limit, device)  # 生成 TRADES 使用的对抗扰动
                x2 = X + v  # 得到 TRADES 对抗样本
                # outputs2 = F.softmax(model(x2) / 2, dim=2).mean(1)  # 原来的输出处理方式，已注释
                outputs2 = model(x2)  # 对对抗样本进行前向传播

                outputs = model(X)  # 对原始样本进行前向传播
                mean_out = F.softmax(outputs, dim=2).mean(1)  # 对时间维度上的 softmax 输出取平均，得到分类概率

                Loss_adv = TET_loss(outputs, y, criterion, args.means, args.lamb)  # 计算原始样本上的 TET 分类损失

                p_s = F.log_softmax(outputs2.mean(1) / 2, dim=1)  # 计算对抗样本输出的 log softmax，温度系数为 2
                p_t = F.softmax(outputs.mean(1) / 2, dim=1)  # 计算原始样本输出的 softmax，温度系数为 2
                kl = F.kl_div(p_s, p_t, size_average=False) * 4 / outputs.shape[0]  # 计算 KL 散度，用于约束对抗输出接近自然输出

                loss = Loss_adv + args.beta * kl  # TRADES 总损失 = 分类损失 + beta * KL 散度

            elif args.Robust_Loss == 'SR':  # 如果鲁棒损失类型是 SR
                X_adv.requires_grad_(True)  # 让输入对抗样本参与梯度计算
                outputs = model(X_adv)  # 对 X_adv 前向传播

                # mean_out = F.softmax(outputs, dim=2).mean(1)  # 原来的概率平均方式，已注释
                mean_out = outputs.mean(1)  # 对时间维度输出取平均，得到分类 logits

                loss1 = TET_loss(outputs, y, criterion, args.means, args.lamb)  # 计算主分类损失

                out = mean_out.gather(1, y.unsqueeze(1)).squeeze()  # 取出每个样本真实类别对应的输出值
                batch = []  # 创建列表，用于存储每个样本的 f 值
                inds = []  # 创建列表，用于存储每个样本最大错误类别的索引
                for j in range(len(mean_out)):  # 遍历 batch 中每个样本
                    mm, ind = torch.cat([mean_out[j, :y[j]], mean_out[j, y[j] + 1:]], dim=0).max(0)  # 找到除真实类别外最大的类别输出
                    f = torch.exp(out[j]) / (torch.exp(out[j]) + torch.exp(mm) + 1e-20)  # 计算真实类别相对最大错误类别的概率式分数
                    batch.append(f)  # 保存当前样本的 f 值
                    inds.append(ind.item())  # 保存当前样本最大错误类别的位置索引
                f1 = torch.stack(batch, dim=0)  # 将所有样本的 f 值拼成张量
                dx = torch.autograd.grad(f1, X_adv, grad_outputs=torch.ones_like(f1, device=device), retain_graph=True)[  # 计算 f1 对输入 X_adv 的梯度
                    0]  # 取返回梯度元组中的第一个梯度
                X_adv.requires_grad_(False)  # 关闭 X_adv 的梯度追踪

                v = dx.detach().sign()  # 取输入梯度符号方向，作为扰动方向

                x2 = X_adv + 0.01 * v  # 沿梯度符号方向微小移动，构造扰动样本

                outputs2 = model(x2).mean(1)  # 对扰动样本前向传播，并对时间维度取平均

                out = outputs2.gather(1, y.unsqueeze(1)).squeeze()  # 取出扰动样本真实类别对应输出
                batch = []  # 创建列表，用于保存扰动后的 f 值
                for j in range(len(outputs2)):  # 遍历 batch 中每个样本
                    mm = torch.cat([outputs2[j, :y[j]], outputs2[j, y[j] + 1:]], dim=0)[inds[j]]  # 取出之前对应的最大错误类别输出
                    f = torch.exp(out[j]) / (torch.exp(out[j]) + torch.exp(mm) + 1e-20)  # 计算扰动后的真实类别相对分数
                    batch.append(f)  # 保存扰动后的 f 值
                f2 = torch.stack(batch, dim=0)  # 将扰动后的 f 值拼成张量

                dl = (f2 - f1) / 0.01  # 用差分近似计算 f 沿扰动方向的变化率

                loss2 = dl.pow(2).mean()  # 将变化率平方后取平均，作为平滑正则损失

                loss = loss1 + args.beta * loss2  # SR 总损失 = 主损失 + beta * 平滑正则损失
                loss = loss.mean()  # 对损失取平均

            else:  # 如果不是 TRADES 或 SR，默认使用普通 AT / 标准 TET 损失
                outputs = model(X_adv)  # 对训练输入进行前向传播
                mean_out = outputs.mean(1)  # 对时间维度输出取平均，得到最终分类 logits
                loss = TET_loss(outputs, y, criterion, args.means, args.lamb)  # 计算 TET 分类损失


            opt.zero_grad()  # 清空上一轮梯度
            loss.backward()  # 反向传播计算梯度
            opt.step()  # 优化器更新模型参数
            # if args.Robust_Loss == 'RAT':  # 原来可能根据 Robust_Loss 判断是否使用 RAT，现在被注释
            if args.RAT:  # 如果开启 RAT
                orthogonal_retraction(model, args.reg)  # 对模型权重进行正交回缩约束

            train_loss += loss.item() * y.size(0)  # 累加当前 batch 的总损失
            train_acc += (mean_out.max(1)[1] == y).sum().item()  # 累加当前 batch 预测正确的样本数
            train_n += y.size(0)  # 累加已经处理的样本数

            if i % 50 == 0:  # 每 50 个 batch 打印一次训练日志
                logger.info("Iter: [{:d}][{:d}/{:d}]\t"  # 日志第一部分：epoch 和 batch 进度
                            "Loss {:.3f}\t"  # 日志第二部分：平均训练损失
                            "Prec@1 {:.3f}\t".format(  # 日志第三部分：Top-1 训练准确率
                    epoch,  # 当前 epoch
                    i,  # 当前 batch 编号
                    len(train_loader),  # 当前 epoch 的总 batch 数
                    train_loss / train_n,  # 当前累计平均训练损失
                    train_acc / train_n)  # 当前累计训练准确率
                )  # logger.info 调用结束
        scheduler.step()  # 一个 epoch 结束后更新学习率
        model.eval()  # 将模型切换到评估模式
        logger.info('Evaluating with standard images...')  # 输出提示：开始标准干净样本评估
        test_loss, test_acc = evaluate_standard(test_loader, model, device)  # 在测试集干净样本上评估 loss 和准确率
        logger.info(  # 输出测试结果
            'Test Loss: %.4f  \t Test Acc: %.4f',  # 日志格式：测试损失和测试准确率
            test_loss, test_acc)  # 填入测试损失和测试准确率

        if args.pretrain == None:  # 如果不是只加载预训练模型进行评估，而是正常训练
            if test_acc > best_clean_acc:  # 如果当前干净准确率超过历史最佳
                best_clean_acc = test_acc  # 更新历史最佳干净准确率
                torch.save(model.state_dict(), os.path.join(args.save_dir, 'weight_c.pth'))  # 保存最佳干净准确率对应的模型权重
                logger.info('Best Acc: %.4f ',  # 输出最佳准确率
                             best_clean_acc)  # 填入最佳干净准确率

            if epoch >= int(args.epochs / 5 * 3):  # 如果训练进入后 40% 阶段，开始评估 PGD 鲁棒性
                logger.info('Evaluating with PGD Attack...')  # 输出提示：开始 PGD 攻击评估
                pgd_loss, pgd_acc = evaluate_pgd(test_loader, model, eps, eps/2, 10,  # 使用 PGD 攻击评估模型鲁棒性
                                                 lower_limit, upper_limit, device)  # 传入输入上下界和设备
                if pgd_acc > best_pgd_acc:  # 如果当前 PGD 准确率超过历史最佳
                    best_pgd_acc = pgd_acc  # 更新历史最佳 PGD 准确率
                    test_acc_best_pgd = test_acc  # 记录该鲁棒模型对应的干净准确率

                    # torch.save(best_state, os.path.join(args.save_dir, 'model.pth'))  # 原来的保存方式，已注释
                    torch.save(model.state_dict(), os.path.join(args.save_dir, 'weight_r.pth'))  # 保存最佳 PGD 鲁棒准确率对应的模型权重
                logger.info(  # 输出 PGD 评估日志
                        'PGD Loss: %.4f \t PGD Acc: %.4f \n Best PGD Acc: %.4f \t Test Acc of best PGD ckpt: %.4f',  # 日志格式
                        pgd_loss, pgd_acc, best_pgd_acc, test_acc_best_pgd)  # 填入 PGD 损失、当前 PGD 准确率、最佳 PGD 准确率和对应干净准确率
                opt.zero_grad()  # 清空优化器梯度，避免评估后残留梯度

        # 每个 epoch 结束后保存“完整训练状态”，用于严格断点续训  # 保存完整 checkpoint，方便中断后继续
        checkpoint = {  # 创建 checkpoint 字典
            'epoch': epoch,  # 保存当前 epoch
            'model_state_dict': model.state_dict(),  # 保存模型参数
            'optimizer_state_dict': opt.state_dict(),  # 保存优化器状态
            'scheduler_state_dict': scheduler.state_dict(),  # 保存学习率调度器状态
            'best_clean_acc': best_clean_acc,  # 保存历史最佳干净准确率
            'best_pgd_acc': best_pgd_acc,  # 保存历史最佳 PGD 准确率
            'test_acc_best_pgd': test_acc_best_pgd,  # 保存最佳 PGD 模型对应的干净准确率
            'args': vars(args),  # 保存当前实验参数
        }  # checkpoint 字典结束
        checkpoint_path = os.path.join(args.save_dir, 'checkpoint_latest.pth')  # 设置最新 checkpoint 保存路径
        torch.save(checkpoint, checkpoint_path)  # 保存 checkpoint 到文件
        logger.info('==> Checkpoint saved: %s', checkpoint_path)  # 输出 checkpoint 保存成功信息

    train_time = time.time()  # 记录训练结束时间
    logger.info('Total train time: %.4f minutes', (train_time - start_train_time) / 60)  # 输出总训练耗时，单位为分钟


    pretrained_model = torch.load(os.path.join(args.save_dir, 'weight_c.pth'), map_location=device, weights_only=True)  # 加载最佳干净准确率模型权重
    state_dict = pretrained_model  # 将加载到的权重赋给 state_dict
    if not list(state_dict.keys())[0].startswith('module.'):  # 如果权重参数名前面没有 module. 前缀
        state_dict = {'module.' + k: v for k, v in pretrained_model.items()}  # 给每个参数名补上 module.，以匹配 DataParallel 模型
    model.load_state_dict(state_dict, strict=False)  # 将最佳干净模型权重加载到当前模型中
    # model.to(args.device)  # 原来的模型移动设备代码，已注释
    model.eval()  # 将模型切换到评估模式
    model.module.normalize = dataset_normalization_e  # 设置模型内部归一化模块，用于后续攻击评估
    model.module.set_backpropagation('bptt', device, alpha=4., SG='atan')  # 设置反向传播为 BPTT，并使用 atan 代理梯度
    from src.attacks.attack import ASSG_SAPGD  # 从 attack.py 导入 ASSG_SAPGD 攻击方法
    atk = ASSG_SAPGD(model, eps=args.eps / 255, steps=100, eot_iter=1, a=0.435)  # 创建 ASSG_SAPGD 攻击器
    evaluate_attack(model, test_loader_e, device, atk, 'esaapgd', logger)  # 使用 ASSG_SAPGD 对模型进行最终对抗鲁棒性评估


if __name__ == "__main__":  
    main() 