from src.framework.utils import *  # 从 utils.py 中导入所有工具函数、常量和类，例如 cifar10_mean、NormalizeByChannelMeanStd 等
from torch.utils.data.dataloader import default_collate  # 导入 PyTorch 默认的数据拼接函数，用于把多个样本组成 batch
from torchvision.transforms import autoaugment, transforms  # 导入 torchvision 的图像增强和 transforms 工具
from torchvision.transforms.functional import InterpolationMode  # 导入插值模式，例如 bilinear、nearest 等
import torchvision  # 导入 torchvision，总包，包含 datasets、transforms、models 等
import math  # 导入数学库
from tonic import DiskCachedDataset  # 从 tonic 中导入磁盘缓存数据集，用于加速事件数据读取
import tonic  # 导入 tonic，主要用于处理事件相机数据集，例如 CIFAR10-DVS
from einops import rearrange, repeat  # 导入张量重排和重复工具
from scipy.stats import norm, binomtest  # 导入正态分布和二项检验函数
from torchvision import datasets, transforms  # 再次导入 datasets 和 transforms，datasets 用于加载 CIFAR/SVHN 等数据集
from torch.utils.data import DataLoader, Subset  # 导入 DataLoader 和 Subset，Subset 用于取数据集子集
from PIL import Image  # 导入 PIL 图像处理库
from torch.utils.data import Dataset, DataLoader  # 再次导入 Dataset 和 DataLoader
import sys  # 导入系统相关库，例如路径、退出程序等

from torch import Tensor  # 导入 torch.Tensor 类型，常用于类型标注
from typing import Tuple  # 导入 Tuple 类型，用于函数返回值或参数类型标注


def get_loaders(dir_, batch_size, dataset='cifar10', worker=4, norm=True, subset=None):
    # 定义一个函数，用于根据数据集名称返回训练集 DataLoader、测试集 DataLoader 和归一化模块
    # dir_：数据存放目录
    # batch_size：每个 batch 的样本数量
    # dataset：数据集名称，默认是 cifar10
    # worker：DataLoader 读取数据时使用的子进程数量
    # norm：是否在 transform 中直接做 Normalize
    # subset：是否只取测试集的一部分，常用于快速测试

    if dataset == 'cifar10' or dataset == 'cifar100':
        # 如果数据集是 CIFAR-10 或 CIFAR-100，就进入这个分支
        # CIFAR-10 和 CIFAR-100 都是 32×32 彩色图像数据集

        if norm:
            # 如果 norm=True，说明直接在 transform 中加入 Normalize
            # 这样送进模型的数据已经是标准化后的数据

            train_transform = transforms.Compose([
                # 定义训练集图像预处理流程

                transforms.RandomCrop(32, padding=4),
                # 随机裁剪图像到 32×32
                # padding=4 表示先在图像四周补 4 个像素，再随机裁剪
                # 这是 CIFAR 常用的数据增强方法，可以提升模型泛化能力

                transforms.RandomHorizontalFlip(),
                # 以一定概率随机水平翻转图像
                # 例如把汽车、动物左右翻转，增加训练样本多样性

                transforms.ToTensor(),
                # 把 PIL 图像或 numpy 图像转成 PyTorch Tensor
                # 同时会把像素值从 0~255 缩放到 0~1

                transforms.Normalize(cifar10_mean, cifar10_std),
                # 使用 CIFAR-10 的均值和标准差进行标准化
                # 标准化公式是：x_norm = (x - mean) / std
            ])

            test_transform = transforms.Compose([
                # 定义测试集图像预处理流程
                # 测试集一般不做随机增强，只做必要转换

                transforms.ToTensor(),
                # 转成 Tensor，并把像素值缩放到 0~1

                transforms.Normalize(cifar10_mean, cifar10_std),
                # 对测试图像进行同样的标准化，保证训练和测试输入分布一致
            ])

            dataset_normalization = None
            # 因为 Normalize 已经写进 transform 里了
            # 所以这里不需要额外返回一个归一化模块

        else:
            # 如果 norm=False，说明 transform 里不直接 Normalize
            # 而是返回一个额外的 dataset_normalization 模块
            # 这种写法常用于对抗攻击场景：模型外部单独处理归一化

            train_transform = transforms.Compose([
                # 定义训练集预处理流程

                transforms.RandomCrop(32, padding=4),
                # 随机裁剪增强

                transforms.RandomHorizontalFlip(),
                # 随机水平翻转增强

                transforms.ToTensor(),
                # 转成 Tensor，但不做 Normalize
            ])

            test_transform = transforms.Compose([
                # 定义测试集预处理流程

                transforms.ToTensor(),
                # 转成 Tensor，但不做 Normalize
            ])

            dataset_normalization = NormalizeByChannelMeanStd(
                mean=cifar10_mean, std=cifar10_std)
            # 创建一个单独的标准化模块
            # 它通常会在模型前面使用，例如 model = nn.Sequential(normalize, model)
            # 这样方便在对抗攻击时控制输入范围

        if dataset == 'cifar10':
            # 如果指定的数据集是 CIFAR-10

            if subset is not None:
                # 如果 subset 不为空，说明测试集只取一部分样本

                train_dataset = datasets.CIFAR10(
                    dir_, train=True, transform=train_transform, download=True)
                # 加载 CIFAR-10 训练集
                # dir_ 是数据保存路径
                # train=True 表示训练集
                # transform=train_transform 表示使用上面定义的数据增强
                # download=True 表示如果本地没有数据，就自动下载

                test_dataset = Subset(datasets.CIFAR10(
                    dir_, train=False, transform=test_transform, download=True), subset)
                # 加载 CIFAR-10 测试集，并用 Subset 取其中一部分
                # train=False 表示测试集
                # subset 通常是一个索引列表，例如 [0,1,2,...]

            else:
                # 如果 subset 是 None，说明使用完整测试集

                train_dataset = datasets.CIFAR10(
                    dir_, train=True, transform=train_transform, download=True)
                # 加载完整 CIFAR-10 训练集

                test_dataset = datasets.CIFAR10(
                    dir_, train=False, transform=test_transform, download=True)
                # 加载完整 CIFAR-10 测试集

        elif dataset == 'cifar100':
            # 如果指定的数据集是 CIFAR-100
            # CIFAR-100 和 CIFAR-10 图像大小一样，但类别数是 100 类

            if subset is not None:
                # 如果只想使用一部分测试集

                train_dataset = datasets.CIFAR100(
                    dir_, train=True, transform=train_transform, download=True)
                # 加载 CIFAR-100 训练集

                test_dataset = Subset(datasets.CIFAR100(
                    dir_, train=False, transform=test_transform, download=True), subset)
                # 加载 CIFAR-100 测试集，并取 subset 指定的子集

            else:
                # 如果使用完整测试集

                train_dataset = datasets.CIFAR100(
                    dir_, train=True, transform=train_transform, download=True)
                # 加载完整 CIFAR-100 训练集

                test_dataset = datasets.CIFAR100(
                    dir_, train=False, transform=test_transform, download=True)
                # 加载完整 CIFAR-100 测试集

        train_loader = torch.utils.data.DataLoader(
            # 创建训练集 DataLoader，用于训练时按 batch 读取数据

            dataset=train_dataset,
            # 指定训练数据集

            batch_size=batch_size,
            # 每个 batch 的样本数量

            shuffle=True,
            # 训练时打乱数据顺序，有助于模型训练更稳定

            pin_memory=True,
            # 如果使用 GPU，pin_memory=True 可以加快 CPU 到 GPU 的数据传输

            num_workers=worker,
            # 使用多少个子进程加载数据
        )

        test_loader = torch.utils.data.DataLoader(
            # 创建测试集 DataLoader

            dataset=test_dataset,
            # 指定测试数据集

            batch_size=batch_size,
            # 测试时每个 batch 的样本数量

            shuffle=False,
            # 测试集不需要打乱顺序，方便复现实验结果

            pin_memory=True,
            # 加快数据传输到 GPU

            num_workers=worker,
            # 测试集加载数据使用的子进程数量
        )

        return train_loader, test_loader, dataset_normalization
        # 返回训练集加载器、测试集加载器和归一化模块
        # 如果 norm=True，dataset_normalization 是 None
        # 如果 norm=False，dataset_normalization 是 NormalizeByChannelMeanStd 模块

    elif dataset == 'svhn':
        # 如果数据集是 SVHN
        # SVHN 是街景门牌数字数据集，也是 32×32 彩色图像

        if norm:
            # 如果直接在 transform 中归一化

            train_transform = transforms.Compose([
                # 定义 SVHN 训练集预处理流程

                transforms.RandomCrop(32, padding=4),
                # 随机裁剪增强

                transforms.ToTensor(),
                # 转成 Tensor

                transforms.Normalize(svhn_mean, svhn_std),
                # 使用 SVHN 的均值和标准差归一化
            ])

            test_transform = transforms.Compose([
                # 定义 SVHN 测试集预处理流程

                transforms.ToTensor(),
                # 转成 Tensor

                transforms.Normalize(svhn_mean, svhn_std),
                # 使用 SVHN 的均值和标准差归一化
            ])

            dataset_normalization = None
            # 因为 transform 已经包含 Normalize，所以不需要额外归一化模块

        else:
            # 如果不在 transform 中归一化，而是额外返回归一化模块

            train_transform = transforms.Compose([
                # 定义训练集 transform

                transforms.RandomCrop(32, padding=4),
                # 随机裁剪增强

                transforms.ToTensor(),
                # 转成 Tensor
            ])

            test_transform = transforms.Compose([
                # 定义测试集 transform

                transforms.ToTensor(),
                # 转成 Tensor
            ])

            dataset_normalization = NormalizeByChannelMeanStd(
                mean=svhn_mean, std=svhn_std)
            # 创建 SVHN 对应的归一化模块

        train_dataset = datasets.SVHN(
            os.path.join(dir_, 'SVHN'), split='train', transform=train_transform, download=True)
        # 加载 SVHN 训练集
        # SVHN 的路径是 dir_/SVHN
        # split='train' 表示训练集

        test_dataset = datasets.SVHN(
            os.path.join(dir_, 'SVHN'), split='test', transform=test_transform, download=True)
        # 加载 SVHN 测试集
        # split='test' 表示测试集

        train_loader = torch.utils.data.DataLoader(
            # 创建 SVHN 训练集 DataLoader

            dataset=train_dataset,
            # 指定训练集

            batch_size=batch_size,
            # 每个 batch 的样本数

            shuffle=True,
            # 训练集打乱

            pin_memory=True,
            # 加速 CPU 到 GPU 的数据传输

            num_workers=worker,
            # 数据加载进程数
        )

        test_loader = torch.utils.data.DataLoader(
            # 创建 SVHN 测试集 DataLoader

            dataset=test_dataset,
            # 指定测试集

            batch_size=batch_size,
            # 每个测试 batch 的样本数

            shuffle=False,
            # 测试集不打乱

            pin_memory=True,
            # 加速数据传输

            num_workers=worker,
            # 数据加载进程数
        )

        return train_loader, test_loader, dataset_normalization
        # 返回 SVHN 的训练加载器、测试加载器和归一化模块

    elif dataset == 'dvsc':
        # 如果数据集是 dvsc，也就是 CIFAR10-DVS
        # 这是事件相机数据，不是普通静态图片

        dataset_normalization = None
        # DVS 数据这里没有额外使用 NormalizeByChannelMeanStd

        train_loader, test_loader, _, _ = get_dvsc10_data(DATA_DIR=dir_, batch_size=batch_size, step=8)
        # 调用 get_dvsc10_data 函数加载 CIFAR10-DVS 数据
        # DATA_DIR=dir_ 表示数据目录
        # batch_size=batch_size 表示 batch 大小
        # step=8 表示把事件流划分成 8 个时间片
        # 返回值有 4 个，但这里只保留 train_loader 和 test_loader
        # 后两个返回值用 _ 忽略

        return train_loader, test_loader, dataset_normalization
        # 返回 DVS 的训练加载器、测试加载器和 None

    else:
        # 如果 dataset 不是上面支持的类型

        return None
        # 返回 None，表示没有对应的数据加载逻辑


def unpack_mix_param(args):
    # 定义函数：从 args 字典中解析 mixup / cutmix / eventmix 相关参数
    # 注意这里 args 应该是字典，而不是 argparse.Namespace

    mix_up = args['mix_up'] if 'mix_up' in args else False
    # 如果 args 中有 'mix_up'，就取它的值
    # 否则默认 False
    # mix_up 是一种数据增强方法，会把两张图和标签按比例混合

    cut_mix = args['cut_mix'] if 'cut_mix' in args else False
    # 如果 args 中有 'cut_mix'，就取它的值
    # 否则默认 False
    # cut_mix 是把一张图的一块区域替换成另一张图的区域

    event_mix = args['event_mix'] if 'event_mix' in args else False
    # 如果 args 中有 'event_mix'，就取它的值
    # 否则默认 False
    # event_mix 通常是针对事件数据的混合增强方法

    beta = args['beta'] if 'beta' in args else 1.
    # mixup/cutmix 中常用 beta 分布采样混合系数
    # 默认 beta=1.0

    prob = args['prob'] if 'prob' in args else .5
    # 使用混合增强的概率
    # 默认 0.5

    num = args['num'] if 'num' in args else 1
    # 混合次数或相关数量参数
    # 默认 1

    num_classes = args['num_classes'] if 'num_classes' in args else 10
    # 类别数量
    # 默认 10，适合 CIFAR-10 / CIFAR10-DVS

    noise = args['noise'] if 'noise' in args else 0.
    # 噪声强度
    # 默认 0，表示不额外加入噪声

    gaussian_n = args['gaussian_n'] if 'gaussian_n' in args else None
    # 高斯噪声相关参数
    # 如果没有指定，则为 None

    return mix_up, cut_mix, event_mix, beta, prob, num, num_classes, noise, gaussian_n
    # 按固定顺序返回所有解析出来的参数


def get_dvsc10_data(DATA_DIR, batch_size, step, **kwargs):
    # 定义函数：加载 CIFAR10-DVS 数据集
    # DATA_DIR：数据根目录
    # batch_size：batch 大小
    # step：时间步数量，也就是把事件流分成多少个时间片
    # **kwargs：额外参数，例如 size、portion、mix_up 等

    """
    获取DVS CIFAR10数据
    :param batch_size: batch size
    :param step: 仿真步长
    :param kwargs:
    :return: (train loader, test loader, mixup_active, mixup_fn)
    """
    # 这是函数说明文档
    # 返回训练 loader、测试 loader、mixup 是否启用、mixup 函数
    # 不过当前代码最后返回的 mixup_fn 是 None

    size = kwargs['size'] if 'size' in kwargs else 48
    # 如果 kwargs 中指定了 size，就使用指定值
    # 否则默认把 DVS 帧插值到 48×48

    sensor_size = tonic.datasets.CIFAR10DVS.sensor_size
    # 获取 CIFAR10-DVS 事件相机传感器尺寸
    # 这个尺寸由 tonic 数据集定义

    train_transform = transforms.Compose([
        # 这里定义的是原始事件流到帧的转换
        # 注意：下面这个 transform 后面会用于 tonic.datasets.CIFAR10DVS

        # tonic.transforms.Denoise(filter_time=10000),
        # 可选：事件去噪
        # 当前被注释掉了，没有生效

        # tonic.transforms.DropEvent(p=0.1),
        # 可选：随机丢弃一部分事件
        # 当前也被注释掉了，没有生效

        tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=step), ])
        # 把事件流转换成帧序列
        # n_time_bins=step 表示分成 step 个时间片
        # 对 SNN 来说，这里的 step 就是时间步数量
        # 输出通常类似 [T, C, H, W]

    test_transform = transforms.Compose([
        # 定义测试集的事件流转换

        # tonic.transforms.Denoise(filter_time=10000),
        # 可选事件去噪，当前未启用

        tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=step), ])
        # 测试集也把事件流转换成 step 个时间帧

    train_dataset = tonic.datasets.CIFAR10DVS(os.path.join(DATA_DIR, 'DVS/DVS_Cifar10'), transform=train_transform)
    # 加载 CIFAR10-DVS 数据集
    # 路径为 DATA_DIR/DVS/DVS_Cifar10
    # transform=train_transform 表示读取事件后先转成帧
    # 注意 tonic 的 CIFAR10DVS 原始数据没有官方 train/test 划分，后面代码会手动划分

    test_dataset = tonic.datasets.CIFAR10DVS(os.path.join(DATA_DIR, 'DVS/DVS_Cifar10'), transform=test_transform)
    # 再加载一份 CIFAR10-DVS 数据集作为测试用
    # 它和 train_dataset 指向同一份原始数据
    # 后面通过不同的 sampler 索引划分训练/测试部分

    train_transform = transforms.Compose([
        # 重新定义 train_transform
        # 这次 transform 不是作用于原始事件，而是作用于已经缓存/转帧后的数据

        lambda x: torch.tensor(x, dtype=torch.float),
        # 把 x 转成 float 类型的 torch.Tensor

        lambda x: F.interpolate(x, size=[size, size], mode='bilinear', align_corners=True),
        # 对帧数据做双线性插值，把空间尺寸变成 size×size
        # 例如默认 size=48，就变成 48×48
        # F.interpolate 一般要求输入形状类似 [N, C, H, W]
        # 这里的 x 很可能是 [T, C, H, W]，把 T 当成 N 来插值

        transforms.RandomCrop(size, padding=size // 12),
        # 对插值后的帧做随机裁剪
        # padding=size//12，例如 size=48 时 padding=4
        # 这是训练集数据增强

        transforms.RandomHorizontalFlip(),
        # 随机水平翻转
        # 对每个样本的所有时间帧一起做翻转
    ])

    test_transform = transforms.Compose([
        # 定义测试集缓存后的 transform

        lambda x: torch.tensor(x, dtype=torch.float),
        # 转成 float 类型 Tensor

        lambda x: F.interpolate(x, size=[size, size], mode='bilinear', align_corners=True),
        # 插值到 size×size
        # 测试集不做随机裁剪和翻转，保证评估稳定
    ])

    train_dataset = DiskCachedDataset(train_dataset,
                                      cache_path=os.path.join(DATA_DIR, 'DVS/DVS_Cifar10/train_cache_{}'.format(step)),
                                      transform=train_transform)
    # 使用 DiskCachedDataset 包装训练数据集
    # 它会把前面的事件转帧结果缓存到磁盘上
    # cache_path 是缓存目录，例如 train_cache_8
    # transform=train_transform 是读取缓存后继续做 Tensor 转换、插值和训练增强
    # 这样可以避免每次训练都重复把事件流转成帧，提高速度

    test_dataset = DiskCachedDataset(test_dataset,
                                     cache_path=os.path.join(DATA_DIR, 'DVS/DVS_Cifar10/test_cache_{}'.format(step)),
                                     transform=test_transform)
    # 使用 DiskCachedDataset 包装测试数据集
    # 测试缓存路径是 test_cache_step
    # 测试 transform 只做 Tensor 转换和插值，不做随机增强

    num_train = len(train_dataset)
    # 获取整个 CIFAR10-DVS 数据集样本数量
    # 这里虽然变量名叫 num_train，但实际上是完整数据集长度

    num_per_cls = num_train // 10
    # 假设数据集一共有 10 类，并且每类样本数量相同
    # 每类样本数量 = 总样本数 / 10

    indices_train, indices_test = [], []
    # 初始化训练索引列表和测试索引列表
    # 后面会按类别划分训练/测试

    portion = kwargs['portion'] if 'portion' in kwargs else .9
    # 如果 kwargs 指定 portion，就使用指定比例
    # 否则默认 0.9
    # portion 表示每个类别中 90% 样本用于训练，剩下 10% 用于测试

    for i in range(10):
        # 遍历 10 个类别
        # i 表示类别编号，从 0 到 9

        indices_train.extend(
            list(range(i * num_per_cls, round(i * num_per_cls + num_per_cls * portion))))
        # 为第 i 类生成训练集索引
        # 起点是 i * num_per_cls
        # 终点是该类前 portion 比例的位置
        # extend 表示把这些索引加入 indices_train 列表中

        indices_test.extend(
            list(range(round(i * num_per_cls + num_per_cls * portion), (i + 1) * num_per_cls)))
        # 为第 i 类生成测试集索引
        # 从该类 portion 后的位置开始
        # 到该类结束位置为止
        # 也就是每类剩下的约 10% 样本作为测试集

    mix_up, cut_mix, event_mix, beta, prob, num, num_classes, noise, gaussian_n = unpack_mix_param(kwargs)
    # 从 kwargs 中解析混合增强相关参数
    # 当前函数只是解析出来，但后面没有真正创建 mixup_fn

    mixup_active = cut_mix | event_mix | mix_up
    # 判断是否启用了任意一种混合增强
    # 这里用的是按位或 |
    # 对 bool 值来说，它的效果类似逻辑 or
    # 只要 cut_mix、event_mix、mix_up 中有一个为 True，mixup_active 就为 True

    train_loader = torch.utils.data.DataLoader(
        # 创建 CIFAR10-DVS 训练 DataLoader

        train_dataset,
        # 指定训练数据集

        batch_size=batch_size,
        # 每个 batch 的样本数量

        sampler=torch.utils.data.sampler.SubsetRandomSampler(indices_train),
        # 使用 SubsetRandomSampler 从 indices_train 中随机采样
        # 这相当于只使用训练索引对应的数据，并且随机打乱

        pin_memory=True,
        # 加快 CPU 到 GPU 的数据传输

        drop_last=True,
        # 如果最后一个 batch 数量不足 batch_size，就丢弃
        # 训练时常用，保证每个 batch 大小一致

        num_workers=8
        # 使用 8 个子进程加载数据
        # 注意这里写死为 8，没有使用外部传入的 worker
    )

    test_loader = torch.utils.data.DataLoader(
        # 创建 CIFAR10-DVS 测试 DataLoader

        test_dataset,
        # 指定测试数据集

        batch_size=batch_size,
        # 每个测试 batch 的样本数

        sampler=torch.utils.data.sampler.SubsetRandomSampler(indices_test),
        # 只从测试索引 indices_test 中采样
        # 因为是 SubsetRandomSampler，所以测试顺序也是随机的
        # 如果希望测试完全固定，可以改成 SequentialSampler 或 Subset

        pin_memory=True,
        # 加快数据传输

        drop_last=False,
        # 测试时不丢弃最后一个 batch
        # 确保所有测试样本都被评估

        num_workers=2
        # 使用 2 个子进程加载测试数据
    )

    return train_loader, test_loader, mixup_active, None
    # 返回训练 loader、测试 loader、是否启用 mixup、mixup 函数
    # 当前 mixup 函数返回 None，说明虽然判断了 mixup_active，但没有实际构造 mixup 操作