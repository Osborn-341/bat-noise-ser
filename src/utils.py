"""Small helpers: config loading (no PyYAML dependency), seeding, logging."""

from __future__ import annotations

import ast
import csv
import os
import random
import time
from typing import Any, Dict

import torch
import torch.nn as nn

__all__ = [
    "load_config",
    "set_seed",
    "count_params",
    "param_table",
    "AverageMeter",
    "CSVLogger",
    "human_time",
]


# ------------------------------------------------------------------- config


def _parse_value(text: str) -> Any:
    text = text.strip()
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if text.lower() in ("null", "none", ""):
        return None
    try:
        return ast.literal_eval(text)
    except Exception:
        return text.strip("\"'")


def load_config(path: str) -> Dict[str, Any]:
    """Parse a *flat* config file: ``key.sub: value``, one per line.

    Only the YAML subset we use is supported (no nesting by indentation), which
    keeps the project free of a PyYAML dependency.
    """
    flat: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            flat[key.strip()] = _parse_value(value)

    cfg: Dict[str, Any] = {}
    for key, value in flat.items():
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


# --------------------------------------------------------------------- seed


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


# -------------------------------------------------------------- parameters


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_table(model: nn.Module) -> str:
    """Per-top-level-module parameter report, for the shape/param checklist."""
    rows = []
    total = 0
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        total += n
        rows.append(f"  {name:<12s} {n:>10,d}")
    rows.append(f"  {'TOTAL':<12s} {total:>10,d}  (~{total * 4 / 1e6:.2f} Mb fp32)")
    return "\n".join(rows)


# ------------------------------------------------------------------ logging


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)


class CSVLogger:
    def __init__(self, path: str, fields) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        new = not os.path.exists(path)
        self.fh = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=list(fields))
        if new:
            self.writer.writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        self.writer.writerow(row)
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def human_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60:d}m{seconds % 60:02d}s"
