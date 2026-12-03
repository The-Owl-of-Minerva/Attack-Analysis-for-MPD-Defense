"""Central model factory for the paper-aligned MPD-SGR experiments."""

from src.framework.snn_vgg_wrn import VGG11SNN, WRN16SNN


def get_model(args, device, node, normalization=None):
    del device
    common = dict(
        node_type=node,
        step=args.time_step,
        num_classes=args.num_classes,
        sum_output=False,
        data_norm=normalization,
        encoder=args.encoder,
    )

    if args.network == "VGG11":
        return VGG11SNN(
            **common,
            threshold=getattr(args, "v_threshold", 1.0),
            tau=getattr(args, "tau", 1.0),
            sg_gamma=getattr(args, "sg_gamma", 1.0),
            tdbn_alpha=getattr(args, "tdbn_alpha", 1.0),
            dropout=getattr(args, "vgg_dropout", 0.0),
        )
    if args.network == "WRN16":
        return WRN16SNN(
            **common,
            threshold=getattr(args, "v_threshold", 1.0),
            tau=getattr(args, "tau", 1.0),
            sg_gamma=getattr(args, "sg_gamma", 1.0),
            tdbn_alpha=getattr(args, "tdbn_alpha", 1.0),
            widen_factor=getattr(args, "wrn_widen_factor", 4),
            dropout=getattr(args, "wrn_dropout", 0.0),
            depth=16,
        )

    # Preserve legacy architectures through lazy imports so VGG11/WRN16
    # training does not depend on importing unrelated model files.
    from src.framework.sew_resnet import BasicBlock, SEWResNetCifar, SEWResNet
    from src.framework.vggsnn import VGG_SNN, VGGCIFAR
    from src.framework.my_node import QGateGrad
    legacy = dict(layer_by_layer=True, act_fun=QGateGrad, **common)
    if args.network == "SEWResNet19C":
        return SEWResNetCifar(BasicBlock, [3, 3, 3], cnf="ADD", **legacy)
    if args.network == "SEWResNet31C":
        return SEWResNetCifar(BasicBlock, [5, 5, 5], cnf="ADD", **legacy)
    if args.network == "SEWResNet43C":
        return SEWResNetCifar(BasicBlock, [7, 7, 7], cnf="ADD", **legacy)
    if args.network == "SEWResNet20":
        return SEWResNet(BasicBlock, [3, 2, 2, 2], cnf="ADD", **legacy)
    if args.network == "SEWResNet26":
        return SEWResNet(BasicBlock, [3, 3, 3, 3], cnf="ADD", **legacy)
    if args.network == "SEWResNet34":
        return SEWResNet(BasicBlock, [3, 4, 6, 3], cnf="ADD", **legacy)
    if args.network == "VGG":
        return VGG_SNN(**legacy)
    if args.network == "VGG_C":
        return VGGCIFAR(**legacy)

    raise ValueError(f"Unsupported network: {args.network!r}")
