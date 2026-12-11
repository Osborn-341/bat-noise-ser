"""Build the CREMA-D manifest: per-file crop bookkeeping + global stats (T1.3).

    python tools/build_manifest.py --index data/CREMA-D/crema_index.csv \
        --out data/CREMA-D/manifest.csv

The manifest records, for every clip, how the fixed 2.5 s window is obtained
(``start`` / ``valid`` / ``pad``).  Stage 2 will add noise **only on the valid
region**, so these columns are the contract for that step.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ser.features import DEFAULT, crop_or_pad, load_wav, log_mel  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--out", default="data/CREMA-D/manifest.csv")
    p.add_argument("--limit", type=int, default=None, help="debug: only first N rows")
    p.add_argument("--stats-sample", type=int, default=500,
                   help="files used to estimate global log-mel mean/std")
    args = p.parse_args()

    root = os.path.dirname(os.path.abspath(args.index))
    df = pd.read_csv(args.index)
    if args.limit:
        df = df.head(args.limit).copy()

    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        path = os.path.join(root, r.path.replace("/", os.sep))
        wav = load_wav(path, DEFAULT.sample_rate)
        clip, info = crop_or_pad(wav, DEFAULT.n_samples, mode="center")
        rows.append(
            dict(
                path=r.path,
                actor=int(r.actor),
                sentence=r.sentence,
                emotion=r.emotion,
                intensity=r.intensity,
                n_orig=int(len(wav)),
                start=info["start"],
                valid=info["valid"],
                pad=info["pad"],
                dur_orig=round(len(wav) / DEFAULT.sample_rate, 4),
            )
        )
        if (i + 1) % 1000 == 0:
            print(f"  scanned {i + 1}/{len(df)}")

    out = pd.DataFrame(rows)
    assert (out["valid"] + out["pad"] == DEFAULT.n_samples).all()
    assert (out["start"] + out["valid"] <= out["n_orig"]).all()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(out)} rows)")

    stats_rows = []
    for r in out.itertuples(index=False):
        path = os.path.join(root, r.path.replace("/", os.sep))
        wav = load_wav(path, DEFAULT.sample_rate)
        clip, _ = crop_or_pad(wav, DEFAULT.n_samples, mode="center")
        stats_rows.append(log_mel(clip, DEFAULT))
        if len(stats_rows) >= args.stats_sample:
            break
    stack = np.stack(stats_rows)  # (N, T, D)
    stats = {
        "mean": float(stack.mean()),
        "std": float(stack.std()),
        "n_files": int(stack.shape[0]),
        "shape": list(stack.shape[1:]),
        "note": "estimated on centered 2.5 s windows; use for input normalisation",
    }
    stats_path = os.path.join(os.path.dirname(args.out), "audio_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(f"log-mel stats over {stats['n_files']} files: mean={stats['mean']:.4f} "
          f"std={stats['std']:.4f} -> {stats_path}")

    print(f"\nframes>target: {(out['n_orig'] > DEFAULT.n_samples).sum()} "
          f"({100 * (out['n_orig'] > DEFAULT.n_samples).mean():.1f}%), "
          f"padded: {(out['pad'] > 0).sum()}")


if __name__ == "__main__":
    main()
