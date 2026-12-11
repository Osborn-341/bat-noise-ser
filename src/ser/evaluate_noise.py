"""Evaluate trained folds under additive noise (stage 2).

    python src/ser/evaluate_noise.py --folds 0 --snrs 20,10,5,0,-5
    python src/ser/evaluate_noise.py --folds all

Conditions: clean, white @ each SNR, babble @ each SNR.  Babble is synthesised
from the *training* actors of the same fold, so no test audio leaks into the
noise.  Noise is mixed into the valid region only (see ``ser.noise``), and the
same (spec, sample index) always produces the same noise, so runs are
comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ser.data import make_loader, split_frames  # noqa: E402
from ser.features import load_wav  # noqa: E402
from ser.metrics import CLASSES  # noqa: E402
from ser.model import BATSpeech, SpeechConfig  # noqa: E402
from ser.noise import NoiseMixer, NoiseSpec, build_babble_pool  # noqa: E402
from ser.train import evaluate  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--splits", default="splits/crema_5fold.json")
    p.add_argument("--folds", default="all")
    p.add_argument("--runs", default="results_speech", help="dir containing fold{k}/best.pt")
    p.add_argument("--out", default=None, help="csv path (default: <runs>/noise_eval.csv)")
    p.add_argument("--snrs", default="20,10,5,0,-5")
    p.add_argument("--pool-size", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def babble_pool(train_df: pd.DataFrame, root: str, size: int, seed: int = 0):
    rows = train_df.sample(min(size, len(train_df)), random_state=seed)
    waves = [
        load_wav(os.path.join(root, str(p).replace("/", os.sep)))
        for p in rows["path"].tolist()
    ]
    return build_babble_pool(waves, max_items=size, seed=seed)


# constants added after the first checkpoints were trained; tolerate them on load
_TOLERATED = ("mel_mean", "mel_std")


def load_weights(model: torch.nn.Module, state_dict: dict) -> None:
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.endswith(_TOLERATED)]
    unexpected = [k for k in unexpected if not k.endswith(_TOLERATED)]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    df = pd.read_csv(args.index)
    with open(args.splits, "r", encoding="utf-8") as fh:
        folds = json.load(fh)["folds"]
    root = os.path.dirname(os.path.abspath(args.index))

    wanted = folds if args.folds == "all" else [f for f in folds if f["fold"] == int(args.folds)]
    snrs = [float(s) for s in args.snrs.split(",")]
    specs = [None] + [NoiseSpec("white", s) for s in snrs] + [NoiseSpec("babble", s) for s in snrs]

    rows_out = []
    for fold in wanted:
        k = fold["fold"]
        ckpt_path = os.path.join(args.runs, f"fold{k}", "best.pt")
        if not os.path.exists(ckpt_path):
            print(f"skip fold {k}: {ckpt_path} missing")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mel_norm = bool(ckpt.get("cfg", {}).get("mel_norm", False))
        model = BATSpeech(
            SpeechConfig(), frontend_kwargs={"normalize_mel": mel_norm}
        ).to(device).eval()
        load_weights(model, ckpt["model"])

        parts = split_frames(df, fold)
        pool = babble_pool(parts["train"], root, args.pool_size, seed=k)
        print(f"\n=== fold {k} ({len(parts['test'])} test clips, best epoch {ckpt.get('epoch')}) ===")

        for spec in specs:
            mixer = NoiseMixer(spec, pool=pool) if spec is not None else None
            loader = make_loader(
                parts["test"], root, train=False, batch_size=32,
                num_workers=args.workers, noise=mixer,
            )
            m, y_true, y_pred = evaluate(model, loader, device)
            name = "clean" if spec is None else spec.name
            dist = np.bincount(y_pred, minlength=len(CLASSES)) / max(1, len(y_pred))
            top = int(dist.argmax())
            print(f"  {name:>12s}  WA={m['wa']:.4f}  UA={m['ua']:.4f}  F1={m['f1']:.4f}"
                  f"  | pred->{CLASSES[top]} {dist[top]:.0%}")
            rows_out.append(dict(
                fold=k, condition=name, wa=m["wa"], ua=m["ua"], f1=m["f1"],
                **{f"pred_{c}": float(d) for c, d in zip(CLASSES, dist)},
            ))

    out = args.out or os.path.join(args.runs, "noise_eval.csv")
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print(f"\nwrote {out}")

    if rows_out:
        table = pd.DataFrame(rows_out)
        print("\nmean over folds:")
        print(table.groupby("condition")[["wa", "ua"]].mean().round(4).to_string())
        pred_cols = [f"pred_{c}" for c in CLASSES]
        print("\nmean prediction distribution (shows collapse under noise):")
        print(table.groupby("condition")[pred_cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
