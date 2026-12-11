"""Evaluate models under *localised* noise (stage 2, the paper's own claim).

The paper motivates block attention by "local noise", yet our global noise sweep
corrupts the whole clip.  Here the corruption is local in time (a short window)
or in frequency (a narrow band), which is what block-level attention is supposed
to tolerate.

    python src/ser/evaluate_local.py --runs results_speech results_noiseaug

Writes ``results_local.csv`` with one row per (model, fold, condition).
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
from ser.evaluate_noise import load_weights  # noqa: E402
from ser.model import BATSpeech, SpeechConfig  # noqa: E402
from ser.noise import LocalNoiseMixer, LocalNoiseSpec  # noqa: E402
from ser.train import evaluate  # noqa: E402

CONDITIONS = [
    ("clean", None),
    ("time_10pct_0dB", LocalNoiseSpec(snr_db=0.0, time_span=(0.45, 0.10))),
    ("time_20pct_0dB", LocalNoiseSpec(snr_db=0.0, time_span=(0.40, 0.20))),
    ("band_0.5-1.5k_0dB", LocalNoiseSpec(snr_db=0.0, band_hz=(500.0, 1500.0))),
    ("band_0.5-1.5k_m5dB", LocalNoiseSpec(snr_db=-5.0, band_hz=(500.0, 1500.0))),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--splits", default="splits/crema_5fold.json")
    p.add_argument("--runs", nargs="+", default=["results_speech", "results_noiseaug"],
                   help="one or more directories containing fold{k}/best.pt")
    p.add_argument("--folds", default="all")
    p.add_argument("--out", default="results_local.csv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    df = pd.read_csv(args.index)
    with open(args.splits, "r", encoding="utf-8") as fh:
        folds = json.load(fh)["folds"]
    if args.folds != "all":
        folds = [f for f in folds if f["fold"] == int(args.folds)]
    root = os.path.dirname(os.path.abspath(args.index))

    rows = []
    for run in args.runs:
        label = os.path.basename(os.path.normpath(run))
        for fold in folds:
            k = fold["fold"]
            ckpt_path = os.path.join(run, f"fold{k}", "best.pt")
            if not os.path.exists(ckpt_path):
                print(f"skip {label} fold {k}: missing checkpoint")
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mel_norm = bool(ckpt.get("cfg", {}).get("mel_norm", False))
            model = BATSpeech(
                SpeechConfig(), frontend_kwargs={"normalize_mel": mel_norm}
            ).to(device).eval()
            load_weights(model, ckpt["model"])

            parts = split_frames(df, fold)
            print(f"\n=== {label} / fold {k} ===")
            for name, spec in CONDITIONS:
                mixer = LocalNoiseMixer(spec) if spec is not None else None
                loader = make_loader(
                    parts["test"], root, train=False, batch_size=32,
                    num_workers=args.workers, noise=mixer,
                )
                m, _, _ = evaluate(model, loader, device)
                print(f"  {name:>18s}  WA={m['wa']:.4f}  UA={m['ua']:.4f}")
                rows.append(dict(model=label, fold=k, condition=name,
                                 wa=m["wa"], ua=m["ua"], f1=m["f1"]))

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")

    if rows:
        table = pd.DataFrame(rows)
        print("\nmean over folds:")
        print(table.groupby(["model", "condition"])[["wa", "ua"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
