"""Train BAT on CREMA-D with actor-disjoint folds (stage 1, T1.7/T1.8).

    python src/ser/train.py --fold 0 --epochs 64          # one fold
    python src/ser/train.py --fold all --epochs 64        # all five folds

Protocol (paper 4.2 / Table 3): 64 epochs, batch 48, AdamW lr 2e-4, weight
decay 5e-4, grad clip 1, 3-epoch warmup, label smoothing 0.1, validation every
3 epochs, model selection by **WA + UA** on the validation actors.

The test set of a fold is evaluated once, after training, with the best
validation checkpoint.  Nothing in the loop looks at it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ser.data import make_loader, split_frames  # noqa: E402
from ser.metrics import confusion_matrix, metrics_from_predictions  # noqa: E402
from ser.model import BATSpeech, SpeechConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--splits", default="splits/crema_5fold.json")
    p.add_argument("--fold", default="0", help="0-4 or 'all'")
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results_speech")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--mel-norm", action="store_true",
                   help="z-normalise the mel branch (mean/std from audio_stats.json)")
    p.add_argument("--noise-aug", action="store_true",
                   help="multi-condition training: mix random noise into training clips")
    p.add_argument("--noise-p", type=float, default=0.5,
                   help="probability that a training clip gets noise")
    p.add_argument("--noise-snr", default="-5,20", help="SNR range for training noise")
    p.add_argument("--noise-kinds", default="white,babble")
    p.add_argument("--noise-bands", action="store_true",
                   help="also band-limit half of the white noise (targets narrowband interference)")
    p.add_argument("--noise-pool", type=int, default=100,
                   help="clean clips used to synthesise babble")
    p.add_argument("--limit-batches", type=int, default=None, help="debug: cap iters/epoch")
    p.add_argument("--folds-dir", default=None, help="override: run a single fold dir")
    p.add_argument("--resume", default=None,
                   help="fold output dir containing last.pt; rewinds to the last validation point")
    return p.parse_args()


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, loader, device, limit=None):
    model.eval()
    ys, ps = [], []
    for i, (x, y) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        x = x.to(device, non_blocking=True)
        pred = model(x).argmax(1).cpu().numpy()
        ps.append(pred)
        ys.append(y.numpy())
    y_true = np.concatenate(ys) if ys else np.array([], dtype=np.int64)
    y_pred = np.concatenate(ps) if ps else np.array([], dtype=np.int64)
    m = metrics_from_predictions(y_true, y_pred)
    m["cm"] = confusion_matrix(y_true, y_pred).tolist()
    return m, y_true, y_pred


def train_fold(args, df, fold, root, device, amp: bool) -> dict:
    k = fold["fold"]
    out_dir = os.path.join(args.out, f"fold{k}")
    os.makedirs(out_dir, exist_ok=True)
    parts = split_frames(df, fold)
    print(f"\n=== fold {k}: train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])} ===")

    train_noise = None
    if args.noise_aug:
        from ser.features import load_wav
        from ser.noise import RandomNoiseMixer, build_babble_pool

        kinds = tuple(k.strip() for k in args.noise_kinds.split(",") if k.strip())
        lo, hi = (float(x) for x in args.noise_snr.split(","))
        pool = []
        if "babble" in kinds:
            rows = parts["train"].sample(min(args.noise_pool, len(parts["train"])), random_state=k)
            waves = [
                load_wav(os.path.join(root, str(p).replace("/", os.sep)))
                for p in rows["path"].tolist()
            ]
            pool = build_babble_pool(waves, max_items=args.noise_pool, seed=k)
        train_noise = RandomNoiseMixer(
            kinds=kinds, snr_range=(lo, hi), p=args.noise_p, pool=pool, seed=args.seed + k,
            band_prob=0.5 if args.noise_bands else 0.0,
        )
        print(f"noise augmentation: kinds={kinds} snr=[{lo},{hi}] p={args.noise_p} "
              f"pool={len(pool)} bands={args.noise_bands}")

    loaders = {
        "train": make_loader(parts["train"], root, True, args.batch_size, args.workers,
                             args.seed + k, noise=train_noise),
        # smaller eval batch: layer 1 holds 40 blocks x 200 tokens, so a 128-sample
        # eval batch would need ~3 GB just for one attention score tensor
        "val": make_loader(parts["val"], root, False, 32, args.workers),
        "test": make_loader(parts["test"], root, False, 32, args.workers),
    }

    # resuming must reuse the previous run's normalisation flag: the state dict
    # is identical either way, so a mismatch would be silent
    mel_norm = args.mel_norm
    if args.resume:
        prev = torch.load(os.path.join(args.resume, "last.pt"), map_location="cpu",
                          weights_only=False)
        mel_norm = bool(prev.get("cfg", {}).get("mel_norm", mel_norm))
        if mel_norm != args.mel_norm:
            print(f"note: resuming with mel_norm={mel_norm} (from checkpoint, ignoring the flag)")

    model = BATSpeech(
        SpeechConfig(),
        frontend_kwargs={"augment": True, "normalize_mel": mel_norm},
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} (~{n_params * 4 / 1e6:.2f} Mb fp32)")

    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = len(loaders["train"])
    if args.limit_batches:
        steps_per_epoch = min(steps_per_epoch, args.limit_batches)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    log_path = os.path.join(out_dir, "log.csv")
    mode = "a" if args.resume else "w"
    with open(log_path, mode, encoding="utf-8") as fh:
        if mode == "w":
            fh.write("epoch,step,lr,train_loss,train_acc,val_wa,val_ua,val_f1,elapsed\n")

    best = {"score": -1.0}
    start_epoch = 0
    step = 0
    lr = args.lr
    if args.resume:
        ck = torch.load(os.path.join(args.resume, "last.pt"), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = int(ck["epoch"]) + 1
        step = int(ck.get("step", 0))
        best = ck.get("best", best)
        print(f"resumed from {args.resume}/last.pt @ epoch {start_epoch} (best WA+UA={best['score']:.4f})")

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_sum, n_seen, correct = 0.0, 0, 0
        for i, (x, y) in enumerate(loaders["train"]):
            if args.limit_batches and i >= args.limit_batches:
                break
            lr = lr_at(step, total_steps, warmup_steps, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            loss_sum += loss.item() * y.numel()
            correct += int((logits.argmax(1) == y).sum())
            n_seen += y.numel()
            step += 1
        train_loss = loss_sum / max(1, n_seen)
        train_acc = correct / max(1, n_seen)

        is_last = epoch == args.epochs - 1
        if (epoch + 1) % args.eval_every == 0 or is_last:
            val, _, _ = evaluate(model, loaders["val"], device, limit=args.limit_batches)
            row = (f"{epoch},{step},{lr:.6f},{train_loss:.4f},{train_acc:.4f},{val['wa']:.4f},"
                   f"{val['ua']:.4f},{val['f1']:.4f},{time.time() - t0:.1f}\n")
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(row)
            print(f"[{k}:{epoch:03d}] lr={lr:.2e} loss={train_loss:.4f} acc={train_acc:.3f} "
                  f"val WA={val['wa']:.3f} UA={val['ua']:.3f} F1={val['f1']:.3f}")

            if val["score"] > best["score"]:
                best = {"score": val["score"], "epoch": epoch, **val}
                torch.save(
                    dict(model=model.state_dict(), epoch=epoch, cfg=vars(args),
                         metrics=val, fold=k),
                    os.path.join(out_dir, "best.pt"),
                )
                print(f"  new best (WA+UA={val['score']:.4f})")

            # resumable snapshot at every validation point
            torch.save(
                dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, step=step,
                     best=best, cfg=vars(args), fold=k),
                os.path.join(out_dir, "last.pt"),
            )

    # ---- single test evaluation with the best checkpoint -------------------
    ckpt = torch.load(os.path.join(out_dir, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    test, y_true, y_pred = evaluate(model, loaders["test"], device)
    print(f"[{k}] TEST WA={test['wa']:.4f} UA={test['ua']:.4f} F1={test['f1']:.4f} "
          f"(best epoch {ckpt['epoch']})")

    # actor column: makes per-speaker error analysis possible (the test loader is
    # sequential, so its order matches parts["test"])
    pred_df = pd.DataFrame(
        {"actor": parts["test"]["actor"].values, "y_true": y_true, "y_pred": y_pred}
    )
    pred_df.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    per_actor = pred_df.groupby("actor").apply(lambda g: (g.y_true == g.y_pred).mean())
    print(f"[{k}] per-actor accuracy: min {per_actor.min():.3f} "
          f"median {per_actor.median():.3f} max {per_actor.max():.3f} "
          f"(worst actor: {int(per_actor.idxmin())})")
    summary = dict(fold=k, n_params=n_params, best_val=best, test=test,
                   train_size=len(parts["train"]), val_size=len(parts["val"]),
                   test_size=len(parts["test"]),
                   per_actor_accuracy={int(a): float(v) for a, v in per_actor.items()})
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    return summary


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    amp = not args.no_amp and device.type == "cuda"
    if amp:
        try:
            if not torch.cuda.is_bf16_supported():
                print("note: bf16 unsupported -> AMP disabled (fp32)")
                amp = False
        except Exception:
            amp = False

    df = pd.read_csv(args.index)
    with open(args.splits, "r", encoding="utf-8") as fh:
        splits = json.load(fh)
    folds = splits["folds"]
    root = os.path.dirname(os.path.abspath(args.index))

    if args.fold != "all":
        k = int(args.fold)
        folds = [f for f in folds if f["fold"] == k]
        if not folds:
            raise SystemExit(f"fold {k} not in {args.splits}")

    summaries = [train_fold(args, df, f, root, device, amp) for f in folds]

    if len(summaries) > 1:
        wa = np.array([s["test"]["wa"] for s in summaries])
        ua = np.array([s["test"]["ua"] for s in summaries])
        print(f"\n=== {len(summaries)} folds ===")
        print(f"WA: {wa.mean():.4f} +/- {wa.std(ddof=1):.4f}")
        print(f"UA: {ua.mean():.4f} +/- {ua.std(ddof=1):.4f}")
        with open(os.path.join(args.out, "aggregate.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(wa_mean=float(wa.mean()), wa_std=float(wa.std(ddof=1)),
                           ua_mean=float(ua.mean()), ua_std=float(ua.std(ddof=1)),
                           per_fold=summaries), fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
