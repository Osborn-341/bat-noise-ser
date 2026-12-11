"""Noise injection for stage 2 (numpy only, testable without torch).

Two rules that matter and are easy to get wrong:

1. **Noise goes on the valid region only.**  Clips shorter than 2.5 s are
   zero-padded; adding noise to the padded zeros would inflate the noise energy
   and make the SNR meaningless (see the manifest's ``valid`` column).
2. **SNR is defined on the clean segment**: ``10*log10(P_clean / P_noise)``.
   The noise is rescaled to hit the target, not the other way round.

Babble is synthesised from CREMA-D itself (mix N random utterances), so no
external noise corpus is required; ``white`` needs nothing at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

__all__ = [
    "NoiseSpec",
    "NoiseMixer",
    "RandomNoiseMixer",
    "LocalNoiseSpec",
    "LocalNoiseMixer",
    "mix_at_snr",
    "snr_db",
    "rms",
    "band_limit",
    "build_babble_pool",
    "default_grid",
]

EPS = 1e-12


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    """Measured SNR of ``noise`` relative to ``clean`` (both same length)."""
    return float(10.0 * np.log10((np.mean(np.square(clean, dtype=np.float64)) + EPS)
                                 / (np.mean(np.square(noise, dtype=np.float64)) + EPS)))


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    """Add ``noise`` to ``clean`` so that the SNR equals ``snr`` dB."""
    if clean.shape != noise.shape:
        raise ValueError(f"shape mismatch: {clean.shape} vs {noise.shape}")
    p_c = np.mean(np.square(clean, dtype=np.float64)) + EPS
    p_n = np.mean(np.square(noise, dtype=np.float64)) + EPS
    gain = np.sqrt(p_c / (10.0 ** (snr / 10.0)) / p_n)
    return (clean + gain * noise).astype(np.float32)


@dataclass
class NoiseSpec:
    """One evaluation condition."""

    kind: str                    # "white" | "babble"
    snr_db: float
    seed: int = 0
    n_sources: int = 4           # babble only

    def __post_init__(self) -> None:
        if self.kind not in ("white", "babble"):
            raise ValueError(f"unknown noise kind: {self.kind}")

    @property
    def name(self) -> str:
        return f"{self.kind}_{int(self.snr_db):+d}dB".replace("+", "p").replace("-", "m")


class NoiseMixer:
    """Callable ``(clip, info, index) -> noisy clip`` for the dataset.

    ``info["valid"]`` marks the real (non-padded) length inside ``clip``; noise
    is only mixed there, the zero padding is left untouched.
    """

    def __init__(self, spec: NoiseSpec, pool: Optional[Sequence[np.ndarray]] = None):
        if spec.kind == "babble" and not pool:
            raise ValueError("babble noise needs a pool of clean waveforms")
        self.spec = spec
        self.pool: List[np.ndarray] = list(pool) if pool else []

    def _white(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(n).astype(np.float32)

    def _babble(self, n: int, rng: np.random.Generator) -> np.ndarray:
        assert self.pool, "empty babble pool"
        acc = np.zeros(n, dtype=np.float64)
        for _ in range(self.spec.n_sources):
            w = self.pool[int(rng.integers(0, len(self.pool)))]
            if len(w) >= n:
                start = int(rng.integers(0, len(w) - n + 1))
                seg = w[start : start + n]
            else:
                seg = np.resize(w, n)
            acc += seg
        acc /= self.spec.n_sources
        return (acc / (rms(acc) + EPS)).astype(np.float32)

    def __call__(self, clip: np.ndarray, info: Optional[dict] = None, index: int = 0) -> np.ndarray:
        valid = int(info["valid"]) if info is not None else len(clip)
        if valid <= 0 or valid > len(clip):
            raise ValueError(f"bad valid length {valid} for clip of {len(clip)}")
        rng = np.random.default_rng((self.spec.seed, index))
        noise = self._white(valid, rng) if self.spec.kind == "white" else self._babble(valid, rng)
        out = clip.copy()
        out[:valid] = mix_at_snr(clip[:valid], noise, self.spec.snr_db)
        return out


def build_babble_pool(
    waveforms: Sequence[np.ndarray], max_items: int = 200, seed: int = 0
) -> List[np.ndarray]:
    """Take a deterministic subset of clean waveforms for babble synthesis."""
    arr = list(waveforms)
    if not arr:
        raise ValueError("empty pool")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(arr))[: min(max_items, len(arr))]
    return [arr[int(i)] for i in idx]


def default_grid(snrs: Sequence[float] = (20, 10, 5, 0, -5)) -> List[NoiseSpec]:
    """White + babble at the usual SNR sweep."""
    out: List[NoiseSpec] = []
    for kind in ("white", "babble"):
        for s in snrs:
            out.append(NoiseSpec(kind=kind, snr_db=float(s)))
    return out


def band_limit(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """Keep only ``lo..hi`` Hz by zeroing out-of-band FFT bins."""
    if lo >= hi:
        raise ValueError(f"empty band [{lo}, {hi}]")
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    keep = (freqs >= lo) & (freqs <= hi)
    if not keep.any():
        raise ValueError(f"band [{lo}, {hi}] contains no FFT bin")
    spec[~keep] = 0.0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def _white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def _babble_noise(pool: Sequence[np.ndarray], n: int, rng: np.random.Generator, n_sources: int) -> np.ndarray:
    """Average ``n_sources`` random clean clips into a unit-RMS babble."""
    acc = np.zeros(n, dtype=np.float64)
    for _ in range(n_sources):
        w = pool[int(rng.integers(0, len(pool)))]
        if len(w) >= n:
            start = int(rng.integers(0, len(w) - n + 1))
            seg = w[start : start + n]
        else:
            seg = np.resize(w, n)
        acc += seg
    acc /= max(1, n_sources)
    return (acc / (rms(acc) + EPS)).astype(np.float32)


@dataclass
class LocalNoiseSpec:
    """Noise confined to part of the time-frequency plane.

    * ``time_span=(start, length)`` in *fractions of the valid region* -- noise
      is only injected inside that window (e.g. a door slam mid-utterance);
    * ``band_hz=(lo, hi)`` -- the noise is band-limited before mixing, so only
      that frequency range is corrupted across the whole clip.

    Either or both may be set.  SNR is measured **inside the affected region**,
    so a short window is not made trivially quiet.
    """

    snr_db: float
    time_span: Optional[Sequence[float]] = None
    band_hz: Optional[Sequence[float]] = None
    seed: int = 0

    @property
    def name(self) -> str:
        parts = []
        if self.time_span is not None:
            parts.append(f"t{self.time_span[1]:.2f}")
        if self.band_hz is not None:
            parts.append(f"b{int(self.band_hz[0])}-{int(self.band_hz[1])}")
        return f"local_{'_'.join(parts) or 'full'}_{int(self.snr_db):+d}dB".replace("+", "p").replace("-", "m")


class LocalNoiseMixer:
    """Inject noise into a time window and/or a frequency band only."""

    def __init__(self, spec: LocalNoiseSpec, sample_rate: int = 16000):
        if spec.time_span is None and spec.band_hz is None:
            raise ValueError("local noise needs a time_span and/or a band_hz")
        if spec.time_span is not None:
            start, length = (float(v) for v in spec.time_span)
            if not (0.0 <= start < 1.0) or not (0.0 < length <= 1.0 - start):
                raise ValueError(f"bad time_span {(start, length)}")
        self.spec = spec
        self.sr = int(sample_rate)

    def window(self, valid: int):
        if self.spec.time_span is None:
            return 0, valid
        start, length = self.spec.time_span
        t0 = int(round(start * valid))
        t1 = min(valid, t0 + max(1, int(round(length * valid))))
        return t0, t1

    def __call__(self, clip: np.ndarray, info: Optional[dict] = None, index: int = 0) -> np.ndarray:
        valid = int(info["valid"]) if info is not None else len(clip)
        if not 0 < valid <= len(clip):
            raise ValueError(f"bad valid length {valid}")
        rng = np.random.default_rng((self.spec.seed, index))
        noise = rng.standard_normal(valid).astype(np.float32)
        if self.spec.band_hz is not None:
            noise = band_limit(noise, self.sr, float(self.spec.band_hz[0]), float(self.spec.band_hz[1]))
        t0, t1 = self.window(valid)
        out = clip.copy()
        out[t0:t1] = mix_at_snr(clip[t0:t1], noise[t0:t1], self.spec.snr_db)
        return out


class RandomNoiseMixer:
    """Training-time augmentation: random kind, random SNR, applied with prob ``p``.

    Unlike :class:`NoiseMixer` this is *not* keyed on the sample index, so the
    same utterance gets different noise every epoch.  The random draw uses
    torch's RNG when available (seeded per worker by the DataLoader), otherwise
    numpy's, so a fixed ``--seed`` still gives a reproducible run.
    """

    def __init__(
        self,
        kinds: Sequence[str] = ("white", "babble"),
        snr_range: Sequence[float] = (-5.0, 20.0),
        p: float = 0.5,
        n_sources: int = 4,
        pool: Optional[Sequence[np.ndarray]] = None,
        seed: int = 0,
        band_prob: float = 0.0,
        band_lo: Sequence[float] = (200.0, 2500.0),
        band_width: Sequence[float] = (200.0, 1200.0),
        sample_rate: int = 16000,
    ):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        if snr_range[0] > snr_range[1]:
            raise ValueError("snr_range must be (min, max)")
        if "babble" in kinds and not pool:
            raise ValueError("babble augmentation needs a pool of clean waveforms")
        if not 0.0 <= band_prob <= 1.0:
            raise ValueError("band_prob must be in [0, 1]")
        self.kinds = tuple(kinds)
        self.snr_range = (float(snr_range[0]), float(snr_range[1]))
        self.p = float(p)
        self.n_sources = int(n_sources)
        self.pool = list(pool) if pool else []
        self.seed = int(seed)
        self.band_prob = float(band_prob)
        self.band_lo = (float(band_lo[0]), float(band_lo[1]))
        self.band_width = (float(band_width[0]), float(band_width[1]))
        self.sr = int(sample_rate)

    @staticmethod
    def _fresh_seed() -> int:
        try:  # reproducible when torch is seeded (DataLoader seeds per worker)
            import torch

            return int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        except Exception:
            return int(np.random.default_rng().integers(0, 2 ** 31 - 1))

    def _noise(self, n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
        if kind == "babble":
            return _babble_noise(self.pool, n, rng, self.n_sources)
        noise = _white_noise(n, rng)
        if self.band_prob > 0.0 and rng.random() < self.band_prob:
            lo = float(rng.uniform(*self.band_lo))
            width = float(rng.uniform(*self.band_width))
            hi = min(lo + width, self.sr / 2.0 - 100.0)
            noise = band_limit(noise, self.sr, lo, hi)
        return noise

    def __call__(self, clip: np.ndarray, info: Optional[dict] = None, index: int = 0) -> np.ndarray:
        if self.p <= 0.0:
            return clip
        seed = self._fresh_seed()
        rng = np.random.default_rng(seed)
        if rng.random() > self.p:
            return clip
        valid = int(info["valid"]) if info is not None else len(clip)
        if not 0 < valid <= len(clip):
            raise ValueError(f"bad valid length {valid}")
        kind = self.kinds[int(rng.integers(0, len(self.kinds)))]
        snr = float(rng.uniform(*self.snr_range))
        noise = self._noise(valid, kind, rng)
        out = clip.copy()
        out[:valid] = mix_at_snr(clip[:valid], noise, snr)
        return out
