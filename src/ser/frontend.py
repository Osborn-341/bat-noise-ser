"""StackedConv1D frontend for the speech branch (stage 1, T1.4).

The paper only shows a block diagram (Fig. 2): a depthwise+pointwise stem, a
residual convolution structure marked "X3", and an output convolution.  The
only hard constraint is that the output must match the log-mel branch,
``(B, 1, 250, 128)``.

Stride bookkeeping (input 40,000 samples = 2.5 s at 16 kHz)
-----------------------------------------------------------
================  ==========================  ========
stage             operation                   length
================  ==========================  ========
stem              depthwise 3 / 2, pointwise  20,000
residual block 1  conv 3 / 2                  10,000
residual block 2  conv 3 / 2                   5,000
residual block 3  conv 3 / 2                   2,500
output conv       conv 25 / 10                250
================  ==========================  ========

Total stride ``2 * 2 * 2 * 2 * 10 = 160`` and ``40000 / 160 = 250``.  After the
four halvings the signal is 2,500 points for 2.5 s, i.e. 1 kHz, so the output
convolution's ``k=25, s=10`` is exactly a 25 ms window with a 10 ms hop -- the
same frame grid as the STFT, which is what keeps the two branches aligned.
"""

from __future__ import annotations

from typing import List

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ser.features import AudioConfig, mel_filterbank

__all__ = [
    "conv1d_out_len",
    "ResidualBlock",
    "StackedConv1D",
    "LogMelBranch",
    "AbsolutePositionEncoding",
    "SpeechFrontend",
    "N_SAMPLES",
    "TARGET_T",
    "TARGET_D",
]

N_SAMPLES = 40000
TARGET_T = 250
TARGET_D = 128


def conv1d_out_len(length: int, kernel: int, stride: int, padding: int = 0) -> int:
    """Length of a Conv1d output: ``floor((L + 2p - k) / s) + 1``."""
    return (length + 2 * padding - kernel) // stride + 1


class ResidualBlock(nn.Module):
    """Two 3x3-equivalent convs with a projection shortcut (Fig. 2 style)."""

    def __init__(self, channels: int, stride: int = 2, negative_slope: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.short = nn.Conv1d(channels, channels, 1, stride, bias=False)
        self.act = nn.LeakyReLU(negative_slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.short(x))


class StackedConv1D(nn.Module):
    """Waveform -> ``(B, 1, T=250, D=128)``, aligned with the log-mel branch."""

    def __init__(
        self,
        in_channels: int = 1,
        width: int = 64,
        out_freq: int = TARGET_D,
        out_len: int = TARGET_T,
        n_blocks: int = 3,
        out_kernel: int = 25,
        out_stride: int = 10,
        out_padding: int = 12,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        self.out_len = out_len
        self.out_freq = out_freq

        self.stem_depth = nn.Conv1d(
            in_channels, in_channels, 3, 2, 1, groups=in_channels, bias=False
        )
        self.stem_point = nn.Conv1d(in_channels, width, 1, bias=False)
        self.stem_bn = nn.BatchNorm1d(width)
        self.act = nn.LeakyReLU(negative_slope, inplace=True)

        self.blocks = nn.Sequential(*[ResidualBlock(width, 2, negative_slope) for _ in range(n_blocks)])
        self.out = nn.Conv1d(width, out_freq, out_kernel, out_stride, out_padding)
        self.out_act = nn.LeakyReLU(negative_slope, inplace=True)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """``wav``: ``(B, 1, N)`` -> ``(B, 1, 250, 128)``."""
        if wav.dim() != 3 or wav.shape[1] != 1:
            raise ValueError(f"expected (B, 1, N), got {tuple(wav.shape)}")

        x = self.act(self.stem_bn(self.stem_point(self.stem_depth(wav))))
        x = self.blocks(x)
        x = self.out_act(self.out(x))  # (B, D, T)
        t = x.shape[-1]
        if t != self.out_len:
            raise RuntimeError(
                f"frontend produced T={t}, expected {self.out_len}; "
                f"input length {wav.shape[-1]} does not match the stride schedule"
            )
        return x.transpose(1, 2).unsqueeze(1)  # (B, 1, T, D)

    @staticmethod
    def length_table(n_samples: int = N_SAMPLES) -> List[int]:
        """Expected length after each stage; used by the tests."""
        lengths = [n_samples]
        lengths.append(conv1d_out_len(lengths[-1], 3, 2, 1))  # stem
        for _ in range(3):
            lengths.append(conv1d_out_len(lengths[-1], 3, 2, 1))
        lengths.append(conv1d_out_len(lengths[-1], 25, 10, 12))  # output conv
        return lengths


class LogMelBranch(nn.Module):
    """Paper eq. (1): ``M = log(melW · STFT(x)^2)`` with a learnable ``melW``.

    Padding is done explicitly with ``reflect`` before ``torch.stft`` so that
    this branch and the numpy reference in ``ser.features`` agree *exactly* on
    the frame grid (``center=True`` conceptually, implemented as manual pad +
    ``center=False``).  The last frame is dropped, giving exactly 250.
    """

    def __init__(
        self,
        cfg: AudioConfig = AudioConfig(),
        learnable: bool = True,
        augment: bool = False,
        n_masks: int = 2,
        time_mask: int = 20,
        freq_mask: int = 10,
        normalize: bool = False,
        mel_mean: float = -7.1311,
        mel_std: float = 4.1698,
    ):
        super().__init__()
        self.cfg = cfg
        self.augment = augment
        self.n_masks = n_masks
        self.time_mask = time_mask
        self.freq_mask = freq_mask
        self.normalize = normalize
        # estimated on 500 centred CREMA-D windows (data/CREMA-D/audio_stats.json)
        # constants, not learned parameters: keep them out of the state dict so
        # checkpoints stay compatible in both directions
        self.register_buffer("mel_mean", torch.tensor(float(mel_mean)), persistent=False)
        self.register_buffer("mel_std", torch.tensor(float(mel_std)), persistent=False)
        fb = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
        self.mel_w = nn.Parameter(torch.from_numpy(fb).float(), requires_grad=learnable)
        self.register_buffer(
            "window", torch.hann_window(cfg.n_fft, periodic=True), persistent=False
        )

    def _spec_augment(self, x: torch.Tensor) -> torch.Tensor:
        """SpecAugment on ``(B, T, D)``; train only, mel branch only (4.2)."""
        B, T, D = x.shape
        fill = x.mean(dim=(1, 2), keepdim=True).expand_as(x)
        t_idx = torch.arange(T, device=x.device).view(1, T)
        d_idx = torch.arange(D, device=x.device).view(1, D)
        for _ in range(self.n_masks):
            w = torch.randint(1, self.time_mask + 1, (B, 1), device=x.device)
            t0 = (torch.rand(B, 1, device=x.device) * (T - w + 1)).long()
            m_t = ((t_idx >= t0) & (t_idx < t0 + w)).unsqueeze(-1)  # (B, T, 1)
            x = torch.where(m_t.expand_as(x), fill, x)

            h = torch.randint(1, self.freq_mask + 1, (B, 1), device=x.device)
            d0 = (torch.rand(B, 1, device=x.device) * (D - h + 1)).long()
            m_d = ((d_idx >= d0) & (d_idx < d0 + h)).unsqueeze(1)  # (B, 1, D)
            x = torch.where(m_d.expand_as(x), fill, x)
        return x

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """``wav``: ``(B, 1, N)`` -> ``(B, 1, 250, 128)``."""
        cfg = self.cfg
        x = wav.squeeze(1)  # (B, N)
        if x.shape[-1] != cfg.n_samples:
            raise ValueError(f"expected {cfg.n_samples} samples, got {x.shape[-1]}")
        pad = cfg.n_fft // 2
        x = F.pad(x, (pad, pad), mode="reflect")
        spec = torch.stft(
            x,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )  # (B, n_freq, n_frames)
        power = spec.abs() ** 2
        # mel_w is (n_mels, n_freq) = (d, f); power is (b, f, t)
        mel = torch.einsum("df,bft->bdt", self.mel_w, power)  # (B, n_mels, n_frames)
        logmel = torch.log(torch.clamp(mel, min=1e-8))
        logmel = logmel[..., : cfg.n_frames]  # drop the last frame -> 250
        if logmel.shape[-1] != cfg.n_frames:
            raise RuntimeError(f"expected {cfg.n_frames} frames, got {logmel.shape[-1]}")
        out = logmel.transpose(1, 2)  # (B, T, D)
        if self.normalize:
            out = (out - self.mel_mean) / self.mel_std
        if self.training and self.augment:
            out = self._spec_augment(out)
        return out.unsqueeze(1)  # (B, 1, T, D)


class AbsolutePositionEncoding(nn.Module):
    """Paper eq. (4): sinusoidal APE over the frame axis, added *before* blocking.

    The tensor is ``(B, C, T, D)``; the *position* ``p`` runs along ``T`` and
    the sinusoid index ``i`` runs along ``D`` (the frequency axis), matching
    ``APE(p, 2i) = sin(p / 10000^(2i/D))`` in the paper.  The encoding is
    broadcast over the channel axis, so ``d_model`` must equal ``D``.
    """

    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[-2]
        if t > self.pe.shape[0]:
            raise ValueError(f"sequence length {t} exceeds max_len {self.pe.shape[0]}")
        return x + self.pe[:t].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)


class SpeechFrontend(nn.Module):
    """Waveform -> ``(B, 96, 125, 64)``, ready for blocking.

    ``concat[mel, conv] -> Conv2d(2->C_mid, s2) -> Conv2d(C_mid->96, s1) -> +APE``
    """

    def __init__(
        self,
        c_mid: int = 96,
        embed_dim: int = 96,
        cfg: AudioConfig = AudioConfig(),
        learnable_mel: bool = True,
        augment: bool = False,
        normalize_mel: bool = False,
    ):
        super().__init__()
        self.mel = LogMelBranch(
            cfg, learnable=learnable_mel, augment=augment, normalize=normalize_mel
        )
        self.conv = StackedConv1D(out_freq=cfg.n_mels, out_len=cfg.n_frames)
        self.embed = nn.Sequential(
            nn.Conv2d(2, c_mid, 3, 2, 1),  # (B, C_mid, 125, 64)
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, embed_dim, 3, 1, 1),  # (B, 96, 125, 64)
            nn.ReLU(inplace=True),
        )
        self.ape = AbsolutePositionEncoding(cfg.n_mels // 2)  # D after the stride-2 conv

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        m = self.mel(wav)                 # (B, 1, 250, 128)
        c = self.conv(wav)                # (B, 1, 250, 128)
        if m.shape != c.shape:
            raise RuntimeError(f"branch shapes differ: mel {tuple(m.shape)} vs conv {tuple(c.shape)}")
        x = torch.cat([m, c], dim=1)      # (B, 2, 250, 128)
        x = self.embed(x)                 # (B, 96, 125, 64)
        return self.ape(x)                # (B, 96, 125, 64)
