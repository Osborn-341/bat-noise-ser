"""Build and validate speaker-disjoint folds for CREMA-D (stage 1, T1.2).

Usage:
    python tools/make_splits.py --index data/CREMA-D/crema_index.csv \
        --out splits/crema_5fold.json
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ser.splits import build_folds, save_folds, validate  # noqa: E402


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--out", default="splits/crema_5fold.json")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-actors", type=int, default=9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--manifests", action="store_true", help="also write per-fold path lists")
    p.add_argument("--drop-dup-labels", action="store_true",
                   help="drop samples whose audio is byte-identical to another label")
    args = p.parse_args()

    df = pd.read_csv(args.index)
    if args.drop_dup_labels:
        before = len(df)
        df = df.drop_duplicates(subset="sha256", keep="first").reset_index(drop=True)
        print(f"dropped {before - len(df)} rows sharing an identical audio hash")

    folds = build_folds(df, n_folds=args.folds, n_val_actors=args.val_actors, seed=args.seed)
    report = validate(df, folds)

    print(f"index   : {args.index}")
    print(f"actors  : {report['n_actors']}   samples: {report['n_samples']}   "
          f"sentences: {report['n_sentences']}")
    print()
    header = f"{'fold':>4} {'#trA':>5} {'#vaA':>5} {'#teA':>5} {'#tr':>6} {'#va':>5} {'#te':>5}"
    print(header)
    print("-" * len(header))
    for f in report["folds"]:
        print(f"{f['fold']:>4} {f['actors']['train']:>5} {f['actors']['val']:>5} "
              f"{f['actors']['test']:>5} {f['samples']['train']:>6} "
              f"{f['samples']['val']:>5} {f['samples']['test']:>5}")

    print("\nclass distribution (test fold):")
    for f in report["folds"]:
        d = f["class_dist"]["test"]
        print(f"  fold {f['fold']}: " + "  ".join(f"{k} {v:.3f}" for k, v in sorted(d.items())))

    if report["warnings"]:
        print("\nwarnings:")
        for w in report["warnings"]:
            print("  -", w)
    if report["sentence_overlap"]:
        print(f"\nnote: all {report['n_sentences']} sentences appear in every split "
              f"(content overlap, expected for CREMA-D; not speaker leakage)")

    meta = {
        "dataset": "CREMA-D",
        "index": args.index,
        "index_sha256": sha256_of(args.index),
        "n_folds": args.folds,
        "n_val_actors": args.val_actors,
        "seed": args.seed,
        "n_actors": report["n_actors"],
        "n_samples": report["n_samples"],
        "drop_dup_labels": bool(args.drop_dup_labels),
    }
    save_folds(args.out, folds, meta)
    print(f"\nwrote {args.out}")

    if args.manifests:
        base = os.path.join(os.path.dirname(args.out) or ".", "manifests")
        os.makedirs(base, exist_ok=True)
        for f, fold in zip(report["folds"], folds):
            k = fold["fold"]
            actor_set = {s: set(fold[s]) for s in ("train", "val", "test")}
            for split in ("train", "val", "test"):
                sub = df[df["actor"].isin(actor_set[split])]
                dst = os.path.join(base, f"fold{k}_{split}.txt")
                with open(dst, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(sub["path"].tolist()) + "\n")
                print(f"  {dst}: {len(sub)} paths")


if __name__ == "__main__":
    main()
