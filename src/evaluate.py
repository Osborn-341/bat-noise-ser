"""Evaluate a trained BAT checkpoint on the CIFAR-10 test set (touch once).

Reports top-1, per-class accuracy, a text confusion matrix, parameter count and
a latency measurement (protocol recorded in the output, since the paper does
not specify one).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from data import build_loaders
from model import BAT, BATConfig
from utils import count_params, load_config

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {})
    model = BAT(BATConfig.from_dict(cfg.get("model", {})))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


@torch.no_grad()
def confusion(model, loader, device, n_cls: int = 10):
    cm = torch.zeros(n_cls, n_cls, dtype=torch.long)
    correct = seen = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
        correct += (pred == y).sum().item()
        seen += y.numel()
    return cm, correct / max(1, seen)


@torch.no_grad()
def latency_ms(model, device, img_size=(32, 32), n: int = 100, warmup: int = 10) -> float:
    """Batch-1 latency in ms; includes host->device copy. Protocol recorded."""
    x = torch.randn(1, 3, *img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="results/best.pt")
    p.add_argument("--config", default="configs/cifar_bat.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device(args.device)
    model, cfg, ckpt = load_model(args.ckpt, device)
    n_params = count_params(model)

    data_cfg = cfg.get("data", {}) or load_config(args.config).get("data", {})
    loaders = build_loaders(
        root=data_cfg.get("root", "./data"),
        batch_size=int(data_cfg.get("batch_size", 128)),
        num_workers=args.workers,
        val_size=int(data_cfg.get("val_size", 5000)),
        seed=int(cfg.get("seed", 0)),
    )

    cm, top1 = confusion(model, loaders["test"], device)
    per_class = (cm.diag() / cm.sum(1).clamp(min=1)).tolist()
    lat = latency_ms(model, device)

    print(f"checkpoint      : {args.ckpt} (epoch {ckpt.get('epoch')}, best val {float(ckpt.get('best') or 0.0):.4f})")
    print(f"params          : {n_params:,} (~{n_params * 4 / 1e6:.2f} Mb fp32)")
    print(f"top-1           : {top1 * 100:.2f}%")
    print(f"latency         : {lat:.3f} ms/img (batch=1, incl. H2D copy, warmup=10, n=100)")
    print("\nper-class accuracy:")
    for i, c in enumerate(CLASSES):
        print(f"  {c:<11s} {per_class[i] * 100:5.1f}%")

    print("\nconfusion matrix (rows = truth, cols = prediction)")
    header = "".join(f"{c[:4]:>7s}" for c in CLASSES)
    print(f"{'':<11s}" + header)
    for i, c in enumerate(CLASSES):
        row = "".join(f"{v:>7d}" for v in cm[i].tolist())
        print(f"{c:<11s}{row}")

    os.makedirs(args.out, exist_ok=True)
    summary = dict(
        ckpt=args.ckpt,
        epoch=ckpt.get("epoch"),
        params=n_params,
        mb_fp32=n_params * 4 / 1e6,
        top1=top1,
        per_class=dict(zip(CLASSES, per_class)),
        confusion=cm.tolist(),
        latency_ms=lat,
        latency_protocol="batch=1, includes host->device copy, warmup=10, n=100",
    )
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\nwrote {os.path.join(args.out, 'summary.json')}")


if __name__ == "__main__":
    main()
