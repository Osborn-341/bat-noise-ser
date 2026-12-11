"""BAT: block and token self-attention.

Axis convention used everywhere in this project
-----------------------------------------------
All tensors are ``(B, C, T, D)``:

* speech: ``T`` = frames, ``D`` = mel bands
* image : ``T`` = width,  ``D`` = height

``FCCE`` always compresses the ``D`` axis.  Block size is written ``(bh, bd)``
where ``bh`` divides ``T`` and ``bd`` divides ``D`` -- this is the paper's
``(h, w)`` (paper: ``numblocks = T/h * D/w``), which is easy to transpose by
mistake, hence the explicit naming.

Token order inside a block is row-major over ``(T, D)``:
``index = dt * bd + dd``.

Implementation notes (recorded in ``deviations.md``)
----------------------------------------------------
* ``cross_mode="alternate"`` (default) follows paper 3.1: block attention and
  cross-block attention alternate across layers.  ``"cross"`` layers replace
  block attention with cross-block attention (same tensor shape).
* ``cross_mode="parallel"`` runs block attention first, then the cross-block
  gate on its output -- an assumption, since the paper only reports that the
  simultaneous variant performed worse.
* ``CrossBlockAttention`` collapses the block pattern to *one* gate per block
  (paper: linear to 1, then broadcast over ``h*w``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "BATConfig",
    "BAT",
    "BATLayer",
    "BlockAttention",
    "CrossBlockAttention",
    "FCCE",
    "blockify",
    "unblockify",
    "pair_index",
    "stage_shapes",
]


# --------------------------------------------------------------------- utils


def pair_index(bh: int, bd: int) -> torch.Tensor:
    """Relative-position-bias lookup indices, shape ``(bh*bd, bh*bd)``.

    ``idx[i, j] = (dt + bh - 1) * (2*bd - 1) + (dd + bd - 1)`` with
    ``dt = t_i - t_j``, ``dd = d_i - d_j``.
    """
    hw = bh * bd
    pos = torch.arange(hw)
    ti, di = pos // bd, pos % bd
    idx = (ti[:, None] - ti[None, :] + bh - 1) * (2 * bd - 1) + (
        di[:, None] - di[None, :] + bd - 1
    )
    return idx.long()


def blockify(x: torch.Tensor, bh: int, bd: int) -> torch.Tensor:
    """``(B, C, T, D) -> (B*nb, bh*bd, C)``."""
    B, C, T, D = x.shape
    nbt, nbd = T // bh, D // bd
    v = x.reshape(B, C, nbt, bh, nbd, bd).permute(0, 2, 4, 1, 3, 5)
    return v.reshape(B * nbt * nbd, C, bh * bd).transpose(1, 2).contiguous()


def unblockify(
    v: torch.Tensor, B: int, C: int, T: int, D: int, bh: int, bd: int
) -> torch.Tensor:
    """Inverse of :func:`blockify`."""
    nbt, nbd = T // bh, D // bd
    x = v.transpose(1, 2).contiguous().reshape(B, nbt, nbd, C, bh, bd)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(B, C, T, D)


# -------------------------------------------------------------------- config


@dataclass
class BATConfig:
    in_chans: int = 3
    num_classes: int = 10
    img_size: Sequence[int] = (32, 32)  # (H, W) of the input image
    dims: Sequence[int] = (128, 256)
    depths: Sequence[int] = (2, 4)
    heads: Sequence[int] = (4, 8)
    # (bh along T, bd along D) per stage
    block_sizes: Sequence[Sequence[int]] = ((8, 8), (4, 4))
    ffn_factor: int = 4
    cross_mode: str = "alternate"  # "alternate" | "parallel" | "off"
    use_fcce: bool = True
    cross_cout: int = 1
    alpha: float = 1.0
    dropout: float = 0.0
    stem_bn: bool = True
    downsample: bool = True

    def __post_init__(self) -> None:
        n = len(self.dims)
        if not (len(self.depths) == n and len(self.heads) == n == len(self.block_sizes)):
            raise ValueError("dims/depths/heads/block_sizes must have equal length")
        for d, h in zip(self.dims, self.heads):
            if d % h:
                raise ValueError(f"dim {d} not divisible by heads {h}")
        if self.cross_mode not in {"alternate", "parallel", "off"}:
            raise ValueError(f"bad cross_mode: {self.cross_mode}")

    @classmethod
    def from_dict(cls, d: dict) -> "BATConfig":
        kw = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("dims", "depths", "heads", "img_size"):
            if k in kw:
                kw[k] = tuple(int(v) for v in kw[k])
        if "block_sizes" in kw:
            kw["block_sizes"] = tuple(tuple(int(v) for v in p) for p in kw["block_sizes"])
        return cls(**kw)


def stage_shapes(cfg: BATConfig):
    """Per-stage ``(T, D, numblocks, hw)``; ``T = W``, ``D = H``."""
    H, W = cfg.img_size
    out = []
    for i, (bh, bd) in enumerate(cfg.block_sizes):
        s = 2 ** i if cfg.downsample else 1
        T, D = W // s, H // s
        if T % bh or D % bd:
            raise ValueError(f"stage {i}: block ({bh},{bd}) does not divide ({T},{D})")
        out.append((T, D, (T // bh) * (D // bd), bh * bd))
    return out


# ------------------------------------------------------------------ modules


class BlockAttention(nn.Module):
    """Multi-head self-attention **inside** each block, plus RPB.

    Input / output: ``(B*nb, hw, C)``.
    """

    def __init__(self, dim: int, heads: int, bh: int, bd: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} not divisible by heads {heads}")
        self.dim, self.heads, self.bh, self.bd = dim, heads, bh, bd
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.rpb = nn.Parameter(torch.zeros((2 * bh - 1) * (2 * bd - 1), heads))
        self.register_buffer("idx", pair_index(bh, bd), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, hw, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(N, hw, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # (3, N, heads, hw, hd)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.rpb[self.idx].permute(2, 0, 1).unsqueeze(0)  # (1, heads, hw, hw)
        attn = (attn + bias).softmax(dim=-1)
        out = (self.drop(attn) @ v).transpose(1, 2).reshape(N, hw, self.dim)
        return self.proj(out)


class CrossBlockAttention(nn.Module):
    """Attention **across** blocks; each block is one token.

    Channel-compress -> reshape so that the block index is the sequence ->
    attention -> sigmoid gate (one scalar per block) -> multiply into ``x``.
    Input / output: ``(B*nb, hw, C)``.
    """

    def __init__(
        self,
        dim: int,
        bh: int,
        bd: int,
        num_blocks: int,
        cout: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim, self.bh, self.bd = dim, bh, bd
        self.nb, self.hw = num_blocks, bh * bd
        self.cout = max(1, int(cout))
        self.scale = self.hw ** -0.5
        self.norm = nn.LayerNorm(self.hw, eps=1e-6)
        self.qkv = nn.Linear(self.hw, 3 * self.hw)
        self.proj = nn.Linear(self.hw, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, hw, C = x.shape
        if hw != self.hw or N % self.nb:
            raise RuntimeError(f"expected N%nb==0 and hw=={self.hw}, got {N} {hw}")
        B = N // self.nb
        # channel compression: pool over the last axis, which is C
        xc = F.adaptive_avg_pool1d(x, self.cout)  # (N, hw, cout)
        xc = (
            xc.reshape(B, self.nb, hw, self.cout)
            .permute(0, 3, 1, 2)
            .reshape(B * self.cout, self.nb, hw)
        )
        h = self.norm(xc)
        qkv = self.qkv(h).reshape(B * self.cout, self.nb, 3, self.hw)
        q, k, v = qkv.permute(2, 0, 1, 3)  # (3, Nc, nb, hw)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.drop(attn.softmax(dim=-1))
        out = attn @ v  # (Nc, nb, hw)
        gate = torch.sigmoid(self.proj(out))  # (Nc, nb, 1)
        gate = gate.reshape(B, self.cout, self.nb, 1).permute(0, 2, 3, 1).mean(-1)
        return x * gate.reshape(B * self.nb, 1, 1)


class FCCE(nn.Module):
    """Frequency compression + channel enhancement.

    ``x.mean(D) -> attention over T -> sigmoid gate -> x * alpha * gate``.
    """

    def __init__(
        self, dim: int, heads: int = 1, alpha: float = 1.0, dropout: float = 0.0
    ):
        super().__init__()
        heads = heads if dim % heads == 0 else 1
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.alpha = alpha
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ce = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def compress(x: torch.Tensor) -> torch.Tensor:
        """Frequency compression ``(B,C,T,D) -> (B,C,T)``: mean over ``D``."""
        return x.mean(dim=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, D = x.shape
        h = self.compress(x).transpose(1, 2)  # (B, T, C)
        h = self.norm(h)
        qkv = self.qkv(h).reshape(B, T, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attn = self.drop(attn)
        y = (attn @ v).transpose(1, 2).reshape(B, T, C)
        y = torch.sigmoid(self.ce(self.proj(y)))  # (B, T, C)
        gate = (self.alpha * y).transpose(1, 2).unsqueeze(-1)  # (B, C, T, 1)
        return x * gate


class FeedForward(nn.Module):
    def __init__(self, dim: int, factor: int = 4, dropout: float = 0.0):
        super().__init__()
        hidden = dim * factor
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.act = nn.SiLU()  # Swish, paper 3.5.4
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class BATLayer(nn.Module):
    """One layer: attention -> sandwich FFN -> FCCE -> FFN, each with residual."""

    def __init__(
        self,
        dim: int,
        heads: int,
        bh: int,
        bd: int,
        num_blocks: int,
        ffn_factor: int,
        mode: str,
        use_fcce: bool,
        cout: int,
        alpha: float,
        dropout: float,
    ):
        super().__init__()
        self.mode = mode
        # paper 4.2: no dropout on the attention scores; dropout only elsewhere
        dropout_attn = 0.0
        self.block_attn = (
            BlockAttention(dim, heads, bh, bd, dropout_attn)
            if mode in ("block", "parallel")
            else None
        )
        self.cross_attn = (
            CrossBlockAttention(dim, bh, bd, num_blocks, cout, dropout_attn)
            if mode in ("cross", "parallel")
            else None
        )
        self.ffn1 = FeedForward(dim, ffn_factor, dropout)
        self.fcce = FCCE(dim, 1, alpha, dropout_attn) if use_fcce else None
        self.ffn2 = FeedForward(dim, ffn_factor, dropout)

    def forward(self, x: torch.Tensor, bh: int, bd: int) -> torch.Tensor:
        B, C, T, D = x.shape
        v = blockify(x, bh, bd)
        s = v
        a = self.block_attn(v) if self.block_attn is not None else v
        if self.cross_attn is not None:
            a = self.cross_attn(a)
        z = self.ffn1(a + s) + a  # eq. (14)
        h = unblockify(z, B, C, T, D, bh, bd)
        if self.fcce is not None:
            h = h + self.fcce(h)
        # FFN is token-wise: its feature axis is C, which is *not* the last axis
        # of (B, C, T, D), so permute to channels-last before applying it.
        out = self.ffn2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return h + out


class BAT(nn.Module):
    def __init__(self, cfg: BATConfig):
        super().__init__()
        self.cfg = cfg
        shapes = stage_shapes(cfg)
        d0 = cfg.dims[0]

        self.stem = nn.Conv2d(cfg.in_chans, d0, 3, 1, 1)
        self.stem_bn = nn.BatchNorm2d(d0) if cfg.stem_bn else nn.Identity()
        self.stem_act = nn.GELU()

        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        layer_index = 0
        for i, (dim, depth, heads, (bh, bd)) in enumerate(
            zip(cfg.dims, cfg.depths, cfg.heads, cfg.block_sizes)
        ):
            _, _, nb, _ = shapes[i]
            layers = []
            for _ in range(depth):
                layers.append(
                    BATLayer(
                        dim,
                        heads,
                        bh,
                        bd,
                        num_blocks=nb,
                        ffn_factor=cfg.ffn_factor,
                        mode=BAT._mode_for(layer_index, cfg.cross_mode),
                        use_fcce=cfg.use_fcce,
                        cout=cfg.cross_cout,
                        alpha=cfg.alpha,
                        dropout=cfg.dropout,
                    )
                )
                layer_index += 1
            self.stages.append(nn.ModuleList(layers))
            if i < len(cfg.dims) - 1:
                self.downs.append(
                    nn.Sequential(
                        nn.Conv2d(dim, cfg.dims[i + 1], 3, 2, 1),
                        nn.BatchNorm2d(cfg.dims[i + 1]),
                        nn.ReLU(inplace=True),
                    )
                )

        self.norm = nn.LayerNorm(cfg.dims[-1], eps=1e-6)
        self.head = nn.Linear(cfg.dims[-1], cfg.num_classes)

    @staticmethod
    def _mode_for(index: int, cross_mode: str) -> str:
        if cross_mode == "off":
            return "block"
        if cross_mode == "alternate":
            # paper 3.1: block attention and cross-block attention alternate
            return "cross" if index % 2 == 1 else "block"
        return "parallel"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, in_chans, H, W)`` -> logits ``(B, num_classes)``."""
        f = self.stem_act(self.stem_bn(self.stem(x)))
        img = f.permute(0, 1, 3, 2).contiguous()  # (B, C, T=W, D=H)
        for i, stage in enumerate(self.stages):
            bh, bd = self.cfg.block_sizes[i]
            for layer in stage:
                img = layer(img, bh, bd)
            if i < len(self.downs):
                img = self._down(img, self.downs[i])
        img = img.mean(dim=(-2, -1))
        return self.head(self.norm(img))

    @staticmethod
    def _down(img: torch.Tensor, block: nn.Sequential) -> torch.Tensor:
        x = img.permute(0, 1, 3, 2)  # (B, C, H, W)
        x = block(x)
        return x.permute(0, 1, 3, 2).contiguous()
