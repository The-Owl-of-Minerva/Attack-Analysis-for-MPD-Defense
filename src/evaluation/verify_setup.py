
from pathlib import Path
import argparse
import torch
import torch.nn as nn

from src.framework.models import get_model
from src.framework.my_node import MyBaseNode, MyLIFNode, TriangleGrad
from src.evaluation.evaluate_vgg11_wrn16_grid import load_manifest, load_state_dict_strict_flexible, make_model_args

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="./configs/checkpoints.json")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--time_step", default=4, type=int)
    p.add_argument("--device_ids", default=[0], type=int, nargs="+")
    p.add_argument("--wrn_widen_factor", default=4, type=int)
    args = p.parse_args()

    args.encoder = "dir"
    args.vgg_dropout = 0.0
    args.wrn_dropout = 0.0

    required = [
        "src/framework/dataset.py", "src/framework/models.py", "src/framework/my_node.py", "src/framework/snn_vgg_wrn.py",
        "src/framework/tdbn.py", "src/framework/utils.py", "src/attacks/snn_classic_attacks.py",
        "src/evaluation/evaluate_vgg11_wrn16_grid.py"
    ]
    missing = [f for f in required if not Path(f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source files: {missing}")

    device = torch.device(
        f"cuda:{args.device_ids[0]}"
        if torch.cuda.is_available() and args.device_ids else "cpu"
    )

    experiments = load_manifest(args.manifest)
    print(f"[OK] manifest: {len(experiments)} experiments")
    print(f"[OK] device: {device}")

    for exp in experiments:
        ckpt = Path(exp.checkpoint)
        if not ckpt.is_file():
            print(f"[MISSING CHECKPOINT] {exp.name}: {ckpt}")
            continue

        model_args = make_model_args(args, exp.network)
        model = get_model(model_args, device, MyLIFNode, normalization=None)
        model = nn.DataParallel(model).to(device)

        model.module.set_backpropagation(
            "bptt", device=device, alpha=1.0, SG="triangle"
        )

        nodes = [m for m in model.modules() if isinstance(m, MyBaseNode)]
        if not nodes:
            raise RuntimeError(f"{exp.name}: no spiking nodes found")
        if not all(isinstance(m.act_fun, TriangleGrad) for m in nodes):
            raise RuntimeError(f"{exp.name}: some nodes are not TriangleGrad")

        load_state_dict_strict_flexible(model, exp.checkpoint, device)
        print(
            f"[OK] {exp.name}: network={exp.network}, "
            f"spiking_nodes={len(nodes)}, strict checkpoint load passed"
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nVerification finished.")
    print("All four checkpoints should show [OK] before attack experiments.")

if __name__ == "__main__":
    main()
