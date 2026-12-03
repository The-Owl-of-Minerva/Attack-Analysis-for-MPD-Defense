"""Run a CPU/GPU structural smoke test before the 300-epoch jobs."""

import argparse
import torch
import torch.nn as nn

from src.framework.models import get_model
from src.framework.my_node import MyBaseNode, MyLIFNode, TriangleGrad
from src.framework.tdbn import ThresholdDependentBatchNorm2d
from src.framework.mpd_sgr_utils import forward_with_mpd_sgr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--network", required=True, choices=["VGG11", "WRN16"])
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--time_step", type=int, default=4)
    args = p.parse_args()
    args.dataset = "cifar10"
    args.num_classes = 10
    args.encoder = "dir"
    args.v_threshold = 1.0
    args.tau = 1.0
    args.sg_gamma = 1.0
    args.tdbn_alpha = 1.0
    args.wrn_widen_factor = 4
    args.wrn_dropout = 0.0
    args.vgg_dropout = 0.0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = get_model(args, device, MyLIFNode, normalization=None)
    model = nn.DataParallel(model).to(device)
    model.module.set_backpropagation("bptt", device=device, alpha=1.0, SG="triangle")
    nodes = [(n,m) for n,m in model.named_modules() if isinstance(m, MyBaseNode)]
    bn = [(n,m) for n,m in model.named_modules() if isinstance(m, ThresholdDependentBatchNorm2d)]
    print(f"network={args.network} nodes={len(nodes)} tdBN={len(bn)}")
    for n,m in nodes:
        print(n, "Vth=", float(m.get_thres()), "tau=", float(m.w), "SG=", type(m.act_fun).__name__)
        assert isinstance(m.act_fun, TriangleGrad)
        assert abs(float(m.get_thres()) - 1.0) < 1e-6
        assert abs(float(m.w) - 1.0) < 1e-6
    x = torch.rand(args.batch_size, 3, 32, 32, device=device)
    y, mpd, log = forward_with_mpd_sgr(model, x, gamma=1.0, skip_last=False)
    print("output_shape=", tuple(y.shape))
    print("mpd_loss=", float(mpd.detach()))
    print("mpd_layers=", log["mpd_sgr_valid_layers"], "/", log["mpd_sgr_candidate_layers"])
    assert y.shape == (args.batch_size, args.time_step, 10)
    assert log["mpd_sgr_valid_layers"] == log["mpd_sgr_candidate_layers"]
    print("PASS")


if __name__ == "__main__":
    main()
