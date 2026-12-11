"""Measure parameters, FLOPs, latency and peak memory (report material).

    python tools/measure_cost.py                       # random init, default config
    python tools/measure_cost.py --ckpt results_noiseaug_band/fold0/best.pt

FLOPs are counted with ``torch.utils.flop_counter`` (torch >= 2.0): matmul, bmm
and conv are counted; the STFT is an FFT and is **not** included, so the number
is a slight underestimate.  The protocol for latency/memory is printed with the
results, because the paper does not specify one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ser.evaluate_noise import load_weights  # noqa: E402
from ser.model import BATSpeech, SpeechConfig  # noqa: E402


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def count_flops(model: torch.nn.Module, x: torch.Tensor) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return float("nan")
    with FlopCounterMode(display=False) as counter:
        with torch.no_grad():
            model(x)
    return float(counter.get_total_flops())


def measure_latency(model, x, warmup=10, runs=100):
    device = x.device
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def measure_peak_memory(model, x):
    if x.device.type != "cuda":
        return float("nan"), float("nan")
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 1e6
    loss = model(x).square().mean()
    loss.backward()
    alloc = torch.cuda.max_memory_allocated() / 1e6 - base
    reserved = torch.cuda.max_memory_reserved() / 1e6
    model.zero_grad(set_to_none=True)
    return float(alloc), float(reserved)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mem-batch", type=int, default=16, help="batch size for the memory probe")
    p.add_argument("--out", default="cost_report")
    args = p.parse_args()

    device = torch.device(args.device)
    cfg = SpeechConfig()
    frontend_kwargs = {"augment": False}
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        frontend_kwargs["normalize_mel"] = bool(ckpt.get("cfg", {}).get("mel_norm", False))
        model = BATSpeech(cfg, frontend_kwargs=frontend_kwargs).to(device)
        load_weights(model, ckpt["model"])
    else:
        model = BATSpeech(cfg, frontend_kwargs=frontend_kwargs).to(device)

    total = count_params(model)
    front = count_params(model.frontend)
    back = count_params(model.backbone)

    x1 = torch.randn(1, 1, 40000, device=device)
    xb = torch.randn(args.mem_batch, 1, 40000, device=device)

    flops = count_flops(model, x1)
    model.eval()
    lat1 = measure_latency(model, x1, warmup=10, runs=100)
    latb = measure_latency(model, xb, warmup=5, runs=20) / args.mem_batch
    model.train()
    alloc, reserved = measure_peak_memory(model, xb)

    rows = [
        ("params total", f"{total:,} (~{total * 4 / 1e6:.2f} Mb fp32)"),
        ("  frontend", f"{front:,} ({100 * front / total:.1f}%)"),
        ("  backbone", f"{back:,} ({100 * back / total:.1f}%)"),
        ("FLOPs / sample (fwd)", f"{flops / 1e9:.2f} GFLOPs" if flops == flops else "n/a"),
        ("latency batch=1", f"{lat1:.2f} ms"),
        (f"latency batch={args.mem_batch} (per sample)", f"{latb:.2f} ms"),
        (f"peak GPU alloc (train, b={args.mem_batch})", f"{alloc:.0f} MB" if alloc == alloc else "n/a"),
        (f"peak GPU reserved (train, b={args.mem_batch})", f"{reserved:.0f} MB" if reserved == reserved else "n/a"),
        ("device", f"{device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")),
        ("torch", torch.__version__),
    ]

    print("\n=== cost report ===\n")
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")

    payload = {k.strip(): v for k, v in rows}
    with open(f"{args.out}.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    with open(f"{args.out}.md", "w", encoding="utf-8") as fh:
        fh.write("# 效率指标\n\n")
        fh.write("| 项 | 值 |\n|---|---|\n")
        for k, v in rows:
            fh.write(f"| {k} | {v} |\n")
        fh.write(
            "\n> FLOPs 由 `torch.utils.flop_counter` 统计，包含矩阵乘与卷积，"
            "**不含 STFT（FFT）**；时延为预热后平均，含 host→device 拷贝。\n"
        )
    print(f"\nwrote {args.out}.md / {args.out}.json")


if __name__ == "__main__":
    main()
