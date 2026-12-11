"""Six-layer speech BAT (stage 1, T1.6).

Assembles the stage-0 primitives (``BATLayer``: block/cross attention + RPB +
FCCE + sandwich FFN) with the speech settings of Table 3:

* **per-layer windows** -- layer 1 uses 25x8, layer 2 uses 5x16, ... (the paper
  gives two window sizes per layer group and does not say how to use them);
* **odd downsampling** -- ``k=3, s=2, p=1`` maps ``L`` to ``(L+1)//2``, so
  125 -> 63 -> 32 (an integer halving would give 62 and break every reshape);
* **cross-block C_out per stage** -- ``C_out = C / C_ini`` with ``C_ini = 96``
  gives 1 / 2 / 4 for the three stages;
* **downsampling block** -- paper eq. (15)-(16): Conv -> ReLU -> BatchNorm,
  then a channel-wise linear map with dropout 0.1 (along the last axis, not a
  2016x2016 matrix).

The APE lives in the frontend (``ser.frontend.SpeechFrontend``), i.e. *before*
blocking, as the paper requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import BATLayer  # stage-0 primitives, src/model.py
from ser.frontend import SpeechFrontend

__all__ = [
    "SpeechConfig",
    "SpeechDownsample",
    "SpeechBAT",
    "BATSpeech",
    "num_blocks",
    "compute_layer_specs",
]


def num_blocks(t: int, d: int, bh: int, bd: int) -> int:
    if t % bh or d % bd:
        raise ValueError(f"window ({bh},{bd}) does not divide ({t},{d})")
    return (t // bh) * (d // bd)


def next_len(length: int, kernel: int = 3, stride: int = 2, padding: int = 1) -> int:
    """Conv output length: ``(L + 1) // 2`` for k=3, s=2, p=1."""
    return (length + 2 * padding - kernel) // stride + 1


@dataclass
class SpeechConfig:
    dims: Sequence[int] = (96, 96, 192, 192, 384, 384)
    heads: Sequence[int] = (4, 4, 8, 8, 12, 12)
    windows: Sequence[Tuple[int, int]] = ((25, 8), (5, 16), (9, 8), (7, 8), (8, 4), (4, 4))
    down_after: Sequence[int] = (1, 3)  # 0-based layer indices
    ffn_factor: int = 2
    cross_ini: int = 96
    use_fcce: bool = True
    alpha: float = 1.0
    dropout: float = 0.1
    num_classes: int = 6
    input_td: Tuple[int, int] = (125, 64)
    cross_mode: str = "alternate"

    def __post_init__(self) -> None:
        if not (len(self.dims) == len(self.heads) == len(self.windows)):
            raise ValueError("dims/heads/windows must have equal length")


def compute_layer_specs(cfg: SpeechConfig) -> List[Dict[str, int]]:
    """Per-layer ``(T, D, window, numblocks, hw, dim, heads, cout)``, in order."""
    t, d = cfg.input_td
    specs: List[Dict[str, int]] = []
    for i, (dim, heads, (bh, bd)) in enumerate(zip(cfg.dims, cfg.heads, cfg.windows)):
        nb = num_blocks(t, d, bh, bd)
        specs.append(
            dict(layer=i, T=t, D=d, bh=bh, bd=bd, num_blocks=nb, hw=bh * bd,
                 dim=dim, heads=heads, cout=max(1, dim // cfg.cross_ini))
        )
        if i in cfg.down_after:
            t, d = next_len(t), next_len(d)
    return specs


class SpeechDownsample(nn.Module):
    """Paper eq. (15)-(16): Conv -> ReLU -> BN, then a channel-wise linear + dropout.

    ``(B, C_in, T, D) -> (B, C_out, (T+1)//2, (D+1)//2)``.
    """

    def __init__(self, c_in: int, c_out: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, 2, 1)
        self.bn = nn.BatchNorm2d(c_out)
        self.fc = nn.Linear(c_out, c_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = img.permute(0, 1, 3, 2)          # (B, C, H=D, W=T)
        x = self.bn(F.relu(self.conv(x)))
        y = x.permute(0, 2, 3, 1)            # (B, H, W, C) -> linear along channels
        y = self.drop(self.fc(y))
        y = y.permute(0, 3, 1, 2)            # (B, C, H, W)
        return y.permute(0, 1, 3, 2)         # (B, C, T, D)


class SpeechBAT(nn.Module):
    """Six layers over ``(B, 96, 125, 64)``, growing channels and shrinking T/D."""

    def __init__(self, cfg: SpeechConfig):
        super().__init__()
        self.cfg = cfg
        self.specs = compute_layer_specs(cfg)

        self.layers = nn.ModuleList()
        for i, spec in enumerate(self.specs):
            mode = "cross" if (cfg.cross_mode == "alternate" and i % 2 == 1) else "block"
            if cfg.cross_mode == "off":
                mode = "block"
            self.layers.append(
                BATLayer(
                    dim=spec["dim"],
                    heads=spec["heads"],
                    bh=spec["bh"],
                    bd=spec["bd"],
                    num_blocks=spec["num_blocks"],
                    ffn_factor=cfg.ffn_factor,
                    mode=mode,
                    use_fcce=cfg.use_fcce,
                    cout=spec["cout"],
                    alpha=cfg.alpha,
                    dropout=cfg.dropout,
                )
            )

        self.downs = nn.ModuleList()
        for i in cfg.down_after:
            self.downs.append(
                SpeechDownsample(cfg.dims[i], cfg.dims[i + 1], cfg.dropout)
            )

        self.norm = nn.LayerNorm(cfg.dims[-1])
        self.head = nn.Linear(cfg.dims[-1], cfg.num_classes)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = img
        down_idx = 0
        for i, layer in enumerate(self.layers):
            spec = self.specs[i]
            x = layer(x, spec["bh"], spec["bd"])
            if i in self.cfg.down_after:
                x = self.downs[down_idx](x)
                down_idx += 1
        x = x.mean(dim=(-2, -1))
        return self.head(self.norm(x))


class BATSpeech(nn.Module):
    """End-to-end: waveform ``(B, 1, 40000)`` -> logits ``(B, 6)``."""

    def __init__(self, cfg: SpeechConfig | None = None, frontend_kwargs: dict | None = None):
        super().__init__()
        self.cfg = cfg or SpeechConfig()
        self.frontend = SpeechFrontend(**(frontend_kwargs or {}))
        self.backbone = SpeechBAT(self.cfg)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.frontend(wav))
