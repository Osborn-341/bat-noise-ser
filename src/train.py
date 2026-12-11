"""Train BAT on CIFAR-10 (stage 0A-4 / optional 0B).

No absolute accuracy target is enforced here: the loss is logged, the best
checkpoint is chosen on a held-out *validation* split (never on the test set),
and the test set is only used by ``evaluate.py``.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import build_loaders
from model import BAT, BATConfig
from utils import AverageMeter, CSVLogger, count_params, human_time, load_config, param_table, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/cifar_bat.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None, help="override train.lr")
    p.add_argument("--warmup-epochs", type=int, default=None, help="override train.warmup_epochs")
    p.add_argument("--subset", type=int, default=None, help="limit #train images (debug)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", default=None)
    p.add_argument("--smoke", action="store_true", help="2 train iters + 1 val iter, then exit")
    p.add_argument("--overfit", type=int, default=None,
                   help="0A-3: fit this many images with smoothing/augmentation dropout off")
    p.add_argument("--overfit-steps", type=int, default=200)
    p.add_argument("--overfit-lr", type=float, default=1e-3)
    return p.parse_args()


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate_split(model, loader, device, max_batches=None):
    model.eval()
    loss_m, correct, seen = AverageMeter(), 0, 0
    crit = nn.CrossEntropyLoss()
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_m.update(crit(logits, y).item(), y.numel())
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.numel()
    return loss_m.avg, correct / max(1, seen)


def run_overfit(model, loader, device, args) -> None:
    """0A-3: fit a tiny batch with label smoothing / augmentation / dropout off.

    Proves only that data -> loss -> backward -> optimizer works end to end.
    A model with a structural bug can still pass this, so it is *not* a
    correctness proof for the architecture.
    """
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0

    x, y = next(iter(loader))
    x, y = x[: args.overfit].to(device), y[: args.overfit].to(device)
    print(
        f"overfit check: {x.shape[0]} images, {args.overfit_steps} steps, "
        f"lr={args.overfit_lr}, label_smoothing=0, augmentation=off, dropout=0"
    )

    crit = nn.CrossEntropyLoss()  # deliberately no label smoothing
    opt = torch.optim.AdamW(model.parameters(), lr=args.overfit_lr, weight_decay=0.0)
    for step in range(args.overfit_steps):
        logits = model(x)
        loss = crit(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == args.overfit_steps - 1:
            acc = (logits.argmax(1) == y).float().mean().item()
            print(f"step {step:4d}  loss {loss.item():.4f}  train acc {acc:.2f}")

    print("reference: smoothing off -> loss floor ~0, acc should reach 1.00;")
    print("           smoothing on  -> floor is H(target) >= 0.5, never 0.")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_seed(seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        print(f"device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        print("device: cpu  (training will be slow; use --device cuda if available)")

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    data_cfg = cfg.get("data", {})
    loaders = build_loaders(
        root=data_cfg.get("root", "./data"),
        batch_size=int(data_cfg.get("batch_size", 128)),
        num_workers=args.workers if args.workers is not None else int(data_cfg.get("num_workers", 4)),
        val_size=int(data_cfg.get("val_size", 5000)),
        seed=seed,
        download=bool(data_cfg.get("download", True)),
        train_subset=args.subset,
        augment=args.overfit is None,
    )
    print(f"train={loaders['num_train']} val={loaders['num_val']} test={loaders['num_test']}")

    model_cfg = BATConfig.from_dict(cfg.get("model", {}))
    model = BAT(model_cfg).to(device)
    n_params = count_params(model)
    print(f"params: {n_params:,} ({n_params * 4 / 1e6:.2f} Mb fp32)")
    print(param_table(model))

    if args.overfit:
        run_overfit(model, loaders["train"], device, args)
        return

    train_cfg = cfg.get("train", {})
    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 200))
    warmup_epochs = (
        args.warmup_epochs if args.warmup_epochs is not None else int(train_cfg.get("warmup_epochs", 20))
    )
    base_lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 0.01))
    wd = float(train_cfg.get("weight_decay", 5e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ls = float(train_cfg.get("label_smoothing", 0.1))
    amp = bool(train_cfg.get("amp", True)) and not args.no_amp and device.type == "cuda"
    if amp:
        # the autocast block below uses bfloat16, which Volta/Pascal GPUs lack
        try:
            bf16_ok = torch.cuda.is_bf16_supported()
        except Exception:
            bf16_ok = False
        if not bf16_ok:
            print("note: bf16 not supported on this GPU -> AMP disabled (fp32)")
            amp = False

    crit = nn.CrossEntropyLoss(label_smoothing=ls)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)
    steps_per_epoch = len(loaders["train"])
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    start_epoch, best = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = ckpt["epoch"] + 1
        best = ckpt.get("best", 0.0)
        print(f"resumed from {args.resume} @ epoch {start_epoch}")

    logger = CSVLogger(
        os.path.join(out_dir, "train_log.csv"),
        ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "sec"],
    )
    step = start_epoch * steps_per_epoch
    lr = base_lr
    t0 = time.time()

    for epoch in range(start_epoch, epochs):
        model.train()
        loss_m, correct, seen = AverageMeter(), 0, 0
        for i, (x, y) in enumerate(loaders["train"]):
            lr = lr_at(step, total_steps, warmup_steps, base_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            loss_m.update(loss.item(), y.numel())
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
            step += 1

            if args.smoke and i >= 1:
                break

        val_loss, val_acc = evaluate_split(model, loaders["val"], device, max_batches=1 if args.smoke else None)
        sec = time.time() - t0
        logger.log(
            dict(
                epoch=epoch,
                lr=round(lr, 6),
                train_loss=round(loss_m.avg, 4),
                train_acc=round(correct / max(1, seen), 4),
                val_loss=round(val_loss, 4),
                val_acc=round(val_acc, 4),
                sec=round(sec, 1),
            )
        )
        print(
            f"[{epoch:03d}/{epochs}] lr={lr:.5f} train loss={loss_m.avg:.4f} acc={correct / max(1, seen):.3f} "
            f"| val loss={val_loss:.4f} acc={val_acc:.3f} | {human_time(sec)}"
        )

        ckpt = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            epoch=epoch,
            best=best,
            cfg=cfg,
            args=vars(args),
        )
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if val_acc > best:
            best = val_acc
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
            print(f"  new best val acc {best:.4f} -> best.pt")

        if args.smoke:
            print("smoke run finished")
            break

    logger.close()
    print(f"done. best val acc = {best:.4f}")


if __name__ == "__main__":
    main()
