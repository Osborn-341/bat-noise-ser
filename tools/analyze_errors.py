"""Error analysis for the CREMA-D runs (report material).

Re-runs the test set with optional noise conditions so that every prediction
carries its metadata (actor, intensity, emotion), then reports:

* per-class precision / recall / F1 (pooled over folds)
* the pooled confusion matrix
* accuracy by acting intensity (HI / MD / LO / XX)
* the per-actor accuracy distribution

    python tools/analyze_errors.py --runs results_speech results_noiseaug results_noiseaug_band
    python tools/analyze_errors.py --runs results_speech results_noiseaug_band \
        --conditions clean white10 band

Writes ``error_analysis.md`` and ``error_analysis.csv``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ser.data import make_loader, split_frames  # noqa: E402
from ser.evaluate_noise import load_weights  # noqa: E402
from ser.metrics import CLASSES, confusion_matrix, per_class_rates, wa_ua  # noqa: E402
from ser.model import BATSpeech, SpeechConfig  # noqa: E402
from ser.noise import LocalNoiseMixer, LocalNoiseSpec, NoiseMixer, NoiseSpec  # noqa: E402


def build_condition(name: str):
    if name == "clean":
        return None
    if name == "white10":
        return NoiseMixer(NoiseSpec("white", 10.0))
    if name == "white0":
        return NoiseMixer(NoiseSpec("white", 0.0))
    if name == "band":
        return LocalNoiseMixer(LocalNoiseSpec(snr_db=0.0, band_hz=(500.0, 1500.0)))
    raise ValueError(f"unknown condition: {name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="data/CREMA-D/crema_index.csv")
    p.add_argument("--splits", default="splits/crema_5fold.json")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", default=["clean"])
    p.add_argument("--folds", default="all")
    p.add_argument("--out", default="error_analysis")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    if not ys:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(ys), np.concatenate(ps)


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
        for cond in args.conditions:
            for fold in folds:
                k = fold["fold"]
                ckpt_path = os.path.join(run, f"fold{k}", "best.pt")
                if not os.path.exists(ckpt_path):
                    continue
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                mel_norm = bool(ckpt.get("cfg", {}).get("mel_norm", False))
                model = BATSpeech(
                    SpeechConfig(), frontend_kwargs={"normalize_mel": mel_norm}
                ).to(device).eval()
                load_weights(model, ckpt["model"])

                parts = split_frames(df, fold)
                loader = make_loader(
                    parts["test"], root, train=False, batch_size=32,
                    num_workers=args.workers, noise=build_condition(cond),
                )
                y_true, y_pred = predict(model, loader, device)
                meta = parts["test"].iloc[: len(y_true)]
                rows.append(pd.DataFrame({
                    "model": label, "condition": cond, "fold": k,
                    "actor": meta["actor"].values,
                    "intensity": meta["intensity"].values,
                    "y_true": y_true, "y_pred": y_pred,
                }))
                m = wa_ua(confusion_matrix(y_true, y_pred))
                print(f"{label:24s} {cond:8s} fold{k}  WA={m['wa']:.4f} UA={m['ua']:.4f}")

    if not rows:
        raise SystemExit("no predictions collected")

    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(f"{args.out}.csv", index=False)

    lines = ["# 误差分析", ""]
    lines.append(f"数据：CREMA-D 5 折测试集；条件：{', '.join(args.conditions)}；"
                 f"模型：{', '.join(sorted(pred['model'].unique()))}。\n")

    # ---- per-class recall / f1 -------------------------------------------
    lines.append("## 1. 逐类 recall（五折合并）\n")
    header = "| 模型 | 条件 | " + " | ".join(CLASSES) + " | macro-F1 |"
    lines.append(header)
    lines.append("|" + "---|" * (len(CLASSES) + 3))
    for (model, cond), g in pred.groupby(["model", "condition"], sort=True):
        cm = confusion_matrix(g["y_true"], g["y_pred"])
        r = per_class_rates(cm)
        cells = " | ".join(f"{v:.3f}" for v in r["recall"])
        lines.append(f"| {model} | {cond} | {cells} | {r['f1'].mean():.3f} |")

    # ---- confusion matrices ------------------------------------------------
    lines.append("\n## 2. 混淆矩阵（行=真实，列=预测，五折合并）\n")
    for (model, cond), g in pred.groupby(["model", "condition"], sort=True):
        cm = confusion_matrix(g["y_true"], g["y_pred"])
        lines.append(f"### {model} / {cond}\n")
        lines.append("| 真实\\预测 | " + " | ".join(CLASSES) + " |")
        lines.append("|" + "---|" * (len(CLASSES) + 1))
        for i, c in enumerate(CLASSES):
            cells = " | ".join(f"{int(v):4d}" for v in cm[i])
            lines.append(f"| **{c}** | {cells} |")
        lines.append("")

    # ---- by intensity ------------------------------------------------------
    lines.append("## 3. 按表演强度分层（准确率）\n")
    hit = pred.assign(hit=(pred.y_true == pred.y_pred).astype(float))
    tbl = hit.groupby(["model", "condition", "intensity"])["hit"].mean().unstack("intensity")
    intensities = list(tbl.columns)
    lines.append("| 模型 | 条件 | " + " | ".join(intensities) + " |")
    lines.append("|" + "---|" * (len(intensities) + 2))
    for (model, cond), row in tbl.iterrows():
        cells = " | ".join("—" if pd.isna(v) else f"{v:.3f}" for v in row.values)
        lines.append(f"| {model} | {cond} | {cells} |")
    lines.append("")

    # ---- per-actor spread --------------------------------------------------
    lines.append("## 4. 逐演员准确率分布\n")
    acc = hit.groupby(["model", "condition", "actor"])["hit"].mean().reset_index()
    spread = acc.groupby(["model", "condition"])["hit"].agg(["mean", "std", "min", "max"])
    lines.append("| 模型 | 条件 | mean | std | min | max |")
    lines.append("|---|---|---|---|---|---|")
    for (model, cond), row in spread.iterrows():
        lines.append(
            f"| {model} | {cond} | {row['mean']:.3f} | {row['std']:.3f} | "
            f"{row['min']:.3f} | {row['max']:.3f} |"
        )
    lines.append("")

    with open(f"{args.out}.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\nwrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()
