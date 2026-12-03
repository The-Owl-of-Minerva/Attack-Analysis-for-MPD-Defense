#这个版本的训练脚本是没有AT的训练脚本

"""Train VGG11/WRN16 with the paper-aligned MPD-SGR objective.

Known paper settings implemented here:
- CIFAR input normalization and direct coding
- T=4 by default for the requested Table-2 setting
- LIF V_th=1, tau=1, hard reset
- exact triangular surrogate gradient with gamma=1
- tdBN
- task CE on time-averaged logits
- L = CE + eta * L_MPD-SGR, eta=0.05
- SGD, lr=0.1, cosine annealing, 300 epochs
- complete checkpoint after every epoch
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch
import torch.nn as nn

from src.framework.dataset import get_loaders
from src.framework.models import get_model
from src.framework.mpd_sgr_utils import clear_mem_recording, forward_with_mpd_sgr
from src.framework.my_node import MyBaseNode, MyLIFNode, TriangleGrad
from src.framework.tdbn import ThresholdDependentBatchNorm2d
from src.framework.utils import evaluate_standard

logger = logging.getLogger(__name__)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--network", required=True, choices=["VGG11", "WRN16"])
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--epochs", default=300, type=int)
    p.add_argument("--device_ids", default=[0], type=int, nargs="+")
    p.add_argument("--worker", default=4, type=int)
    p.add_argument("--lr", default=0.1, type=float)
    p.add_argument("--momentum", default=0.9, type=float)
    p.add_argument("--weight_decay", default=5e-4, type=float)
    p.add_argument("--time_step", default=4, type=int)
    p.add_argument("--encoder", default="dir", choices=["dir", "poi"])
    p.add_argument("--v_threshold", default=1.0, type=float)
    p.add_argument("--tau", default=1.0, type=float)
    p.add_argument("--sg_gamma", default=1.0, type=float)
    p.add_argument("--tdbn_alpha", default=1.0, type=float)
    p.add_argument("--mpd_eta", default=0.05, type=float)
    p.add_argument("--mpd_gamma", default=1.0, type=float)
    p.add_argument("--mpd_skip_last", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--strict_mpd_layers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--min_mpd_layers", default=2, type=int)
    p.add_argument("--wrn_widen_factor", default=4, type=int)
    p.add_argument("--wrn_dropout", default=0.0, type=float)
    p.add_argument("--vgg_dropout", default=0.0, type=float)
    p.add_argument("--seed", default=3142, type=int)
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--resume", default=None, help="checkpoint path or 'auto'")
    p.add_argument("--log_every", default=50, type=int)
    return p.parse_args()


def validate_args(a):
    positive = ["batch_size", "epochs", "time_step", "lr", "v_threshold", "tau", "sg_gamma", "tdbn_alpha", "mpd_gamma"]
    for key in positive:
        if getattr(a, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if a.mpd_eta < 0:
        raise ValueError("mpd_eta must be nonnegative")
    if a.network == "WRN16" and a.wrn_widen_factor != 4:
        raise ValueError("This paper-aligned package fixes WRN16 to WRN-16-4")
    if abs(a.sg_gamma - a.mpd_gamma) > 1e-12:
        raise ValueError("SG gamma and MPD gamma must match")


def seed_everything(seed, deterministic):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def get_device(a):
    if torch.cuda.is_available() and a.device_ids:
        if len(a.device_ids) != 1:
            raise RuntimeError("MPD membrane collection requires one GPU per process")
        return torch.device(f"cuda:{a.device_ids[0]}")
    a.device_ids = []
    return torch.device("cpu")


def configure_logging(save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(save_dir / "output_mpd_sgr.log", mode="a", encoding="utf-8"), logging.StreamHandler()]
    logging.basicConfig(format="[%(asctime)s] - %(message)s", datefmt="%Y/%m/%d %H:%M:%S", level=logging.INFO, handlers=handlers, force=True)


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def atomic_save(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def align_prefix(state_dict, target_keys):
    source = list(state_dict)
    target = list(target_keys)
    if not source or not target:
        return state_dict
    s = source[0].startswith("module.")
    t = target[0].startswith("module.")
    if s and not t:
        return {k.removeprefix("module."): v for k, v in state_dict.items()}
    if t and not s:
        return {f"module.{k}": v for k, v in state_dict.items()}
    return state_dict


def validate_model_configuration(model, args):
    nodes = [(n, m) for n, m in model.named_modules() if isinstance(m, MyBaseNode)]
    tdbn = [(n, m) for n, m in model.named_modules() if isinstance(m, ThresholdDependentBatchNorm2d)]
    if len(nodes) < args.min_mpd_layers:
        raise RuntimeError(f"Only {len(nodes)} spiking nodes found")
    if not tdbn:
        raise RuntimeError("No tdBN layer found")
    for name, node in nodes:
        th = float(node.get_thres().detach().cpu())
        if abs(th - args.v_threshold) > 1e-6:
            raise RuntimeError(f"{name}: threshold={th}, expected {args.v_threshold}")
        if isinstance(node, MyLIFNode):
            tau = float(node.w.detach().cpu())
            if abs(tau - args.tau) > 1e-6:
                raise RuntimeError(f"{name}: tau={tau}, expected {args.tau}")
        if not isinstance(node.act_fun, TriangleGrad):
            raise RuntimeError(f"{name}: training SG is {type(node.act_fun).__name__}, expected TriangleGrad")
    logger.info("Paper config check passed: nodes=%d tdBN=%d Vth=%.3f tau=%.3f gamma=%.3f", len(nodes), len(tdbn), args.v_threshold, args.tau, args.sg_gamma)
    for idx, (name, node) in enumerate(nodes):
        logger.info("Node %02d: %s (%s)", idx, name, type(node).__name__)


def check_mpd(log, args):
    total = int(log.get("mpd_sgr_total_nodes", -1))
    candidates = int(log.get("mpd_sgr_candidate_layers", -1))
    valid = int(log.get("mpd_sgr_valid_layers", -1))
    terms = int(log.get("mpd_sgr_terms", -1))
    logger.info("First-batch MPD check: total=%d candidates=%d valid=%d terms=%d", total, candidates, valid, terms)
    if valid < args.min_mpd_layers:
        raise RuntimeError(f"Only {valid} MPD layers recorded")
    if args.strict_mpd_layers and valid != candidates:
        failed = [(k, v) for k, v in log.items() if k.endswith("_status") and v != "valid"]
        raise RuntimeError(f"MPD layer recording incomplete: {failed}")


def main():
    args = get_args()
    validate_args(args)
    seed_everything(args.seed, args.deterministic)
    device = get_device(args)
    args.num_classes = 10 if args.dataset == "cifar10" else 100
    args.node_type = "LIF"
    args.train_sg = "triangle"

    save_dir = Path("./ckpt") / args.dataset / args.network / args.save_dir
    configure_logging(save_dir)
    logger.info("Arguments: %s", vars(args))
    logger.info("Working directory: %s", Path.cwd().resolve())
    logger.info("Checkpoint directory: %s", save_dir.resolve())

    train_loader, test_loader, _ = get_loaders(args.data_dir, args.batch_size, dataset=args.dataset, worker=args.worker, norm=True)
    model = get_model(args, device, MyLIFNode, normalization=None)
    model = nn.DataParallel(model, device_ids=args.device_ids) if args.device_ids else nn.DataParallel(model)
    model.to(device)
    unwrap(model).set_backpropagation("bptt", device=device, alpha=args.sg_gamma, SG="triangle")
    validate_model_configuration(model, args)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_clean_acc = 0.0
    resume_path = None
    if args.resume:
        resume_path = save_dir / "checkpoint_latest.pth" if str(args.resume).lower() == "auto" else Path(args.resume)
    if resume_path is not None:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        saved = ckpt.get("args", {})
        for key in ["dataset", "network", "time_step", "v_threshold", "tau", "sg_gamma", "mpd_gamma", "tdbn_alpha", "wrn_widen_factor"]:
            if key in saved and saved[key] != getattr(args, key):
                raise ValueError(f"Resume mismatch {key}: {saved[key]} vs {getattr(args, key)}")
        state = align_prefix(ckpt["model_state_dict"], model.state_dict().keys())
        model.load_state_dict(state, strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_clean_acc = float(ckpt.get("best_clean_acc", 0.0))
        logger.info("Resumed from %s; next epoch=%d", resume_path.resolve(), start_epoch + 1)

    started = time.time()
    first_batch_checked = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss_sum = task_loss_sum = mpd_loss_sum = 0.0
        correct = count = 0
        last_log: Dict[str, Any] = {}

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs, mpd_loss, mpd_log = forward_with_mpd_sgr(model, images, gamma=args.mpd_gamma, skip_last=args.mpd_skip_last)
            if outputs.dim() != 3:
                raise RuntimeError(f"Expected [B,T,C], got {tuple(outputs.shape)}")
            mean_logits = outputs.mean(dim=1)
            task_loss = criterion(mean_logits, labels)
            loss = task_loss + args.mpd_eta * mpd_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch} batch={batch_idx}")
            loss.backward()
            optimizer.step()
            clear_mem_recording(model)

            if not first_batch_checked:
                check_mpd(mpd_log, args)
                first_batch_checked = True

            b = labels.size(0)
            total_loss_sum += float(loss.detach()) * b
            task_loss_sum += float(task_loss.detach()) * b
            mpd_loss_sum += float(mpd_loss.detach()) * b
            correct += int((mean_logits.argmax(1) == labels).sum())
            count += b
            last_log = mpd_log

            if batch_idx % args.log_every == 0:
                logger.info("Epoch %d/%d batch %d/%d total=%.5f CE=%.5f MPD=%.5f acc=%.4f valid_layers=%s", epoch+1, args.epochs, batch_idx, len(train_loader), total_loss_sum/max(count,1), task_loss_sum/max(count,1), mpd_loss_sum/max(count,1), correct/max(count,1), mpd_log.get("mpd_sgr_valid_layers"))

        scheduler.step()
        clean_loss, clean_acc = evaluate_standard(test_loader, model, device)
        logger.info("Epoch %d/%d train_total=%.5f train_CE=%.5f train_MPD=%.5f train_acc=%.4f clean_loss=%.5f clean_acc=%.4f lr=%.6g", epoch+1, args.epochs, total_loss_sum/count, task_loss_sum/count, mpd_loss_sum/count, correct/count, clean_loss, clean_acc, scheduler.get_last_lr()[0])

        if clean_acc > best_clean_acc:
            best_clean_acc = clean_acc
            atomic_save(model.state_dict(), save_dir / "weight_c.pth")
            logger.info("New best clean accuracy: %.4f", best_clean_acc)

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_clean_acc": best_clean_acc,
            "current_clean_acc": clean_acc,
            "last_mpd_log": last_log,
            "args": vars(args),
        }
        atomic_save(payload, save_dir / "checkpoint_latest.pth")

    atomic_save(model.state_dict(), save_dir / "weight_final.pth")
    logger.info("Training complete in %.2f hours; best clean acc=%.4f", (time.time()-started)/3600.0, best_clean_acc)


if __name__ == "__main__":
    main()
