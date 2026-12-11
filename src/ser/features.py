"""Audio preprocessing reference for CREMA-D (stage 1, T1.3).

Deliberately dependency-free: WAV reading uses the stdlib ``wave`` module and
STFT / Mel use numpy only.  These numpy functions are the *reference*
implementation; the training path will re-implement the learnable parts in
torch and is checked against this file.

Axis convention
---------------
``log_mel`` returns ``(T, D)`` = ``(250, 128)`` for a 2.5 s clip.  A batched
torch tensor is ``(B, C, T, D)`` with ``C = 1`` for the mel branch.

Frame count
-----------
``40000 / 160 = 250`` is the *target*, not what STFT produces:

* ``center=True``  -> ``1 + 40000 // 160 = 251`` frames
* ``center=False`` -> ``1 + (40000 - 400) // 160 = 248`` frames

So we always use ``center=True`` and drop the last frame (see ``log_mel``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = [
    "AudioConfig",
    "load_wav",
    "crop_or_pad",
    "stft_power",
    "mel_filterbank",
    "log_mel",
    "spec_augment",
]

EPS = 1e-8


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    duration_sec: float = 2.5
    n_fft: int = 400          # 25 ms
    hop_length: int = 160     # 10 ms
    n_mels: int = 128
    fmin: float = 0.0
    fmax: Optional[float] = None  # defaults to sample_rate / 2
    center: bool = True
    pad_mode: str = "reflect"

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_sec * self.sample_rate))  # 40000

    @property
    def n_frames(self) -> int:
        return self.n_samples // self.hop_length  # 250

    @property
    def n_freq(self) -> int:
        return 1 + self.n_fft // 2  # 201


DEFAULT = AudioConfig()


# ------------------------------------------------------------------ waveform


def load_wav(path: str, expected_sr: int = 16000) -> np.ndarray:
    """Read a mono 16-bit PCM WAV into ``float32`` in ``[-1, 1]``.

    CREMA-D is uniformly 16 kHz / mono / 16-bit; anything else raises, because
    silently resampling would change the frame count.
    """
    import wave

    with wave.open(path, "rb") as w:
        sr, n_ch, sampwidth, n_frames = (
            w.getframerate(),
            w.getnchannels(),
            w.getsampwidth(),
            w.getnframes(),
        )
        raw = w.readframes(n_frames)
    if sr != expected_sr:
        raise ValueError(f"{path}: sample rate {sr} != {expected_sr}")
    if n_ch != 1:
        raise ValueError(f"{path}: {n_ch} channels, expected mono")
    if sampwidth != 2:
        raise ValueError(f"{path}: sample width {sampwidth} bytes, expected 16-bit")

    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return x


def crop_or_pad(
    wav: np.ndarray,
    n_samples: int = 40000,
    mode: str = "center",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Return a fixed-length clip plus its bookkeeping.

    ``info`` has ``start``, ``valid``, ``pad`` with
    ``valid + pad == n_samples`` and ``start + valid <= len(wav)``.

    ``mode="center"`` (deterministic) is for validation/test;
    ``mode="random"`` is the training-time crop (equivalent to jitter).
    """
    n = len(wav)
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if mode not in ("center", "random"):
        raise ValueError(f"bad mode: {mode}")

    if n >= n_samples:
        if mode == "center":
            start = (n - n_samples) // 2
        else:
            rng = rng if rng is not None else np.random.default_rng()
            start = int(rng.integers(0, n - n_samples + 1))
        out = wav[start : start + n_samples]
        info = {"start": int(start), "valid": int(n_samples), "pad": 0}
    else:
        out = np.zeros(n_samples, dtype=np.float32)
        out[:n] = wav
        start, valid, pad = 0, n, n_samples - n
        info = {"start": 0, "valid": int(valid), "pad": int(pad)}

    assert len(out) == n_samples
    assert info["valid"] + info["pad"] == n_samples
    assert info["start"] + info["valid"] <= n
    return out.astype(np.float32, copy=False), info


# --------------------------------------------------------------------- STFT


def stft_power(
    wav: np.ndarray,
    n_fft: int = 400,
    hop_length: int = 160,
    center: bool = True,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """Power spectrogram ``(n_frames, 1 + n_fft/2)``."""
    if center:
        wav = np.pad(wav, (n_fft // 2, n_fft // 2), mode=pad_mode)
    if len(wav) < n_fft:
        raise ValueError("signal shorter than n_fft")
    n_frames = 1 + (len(wav) - n_fft) // hop_length
    window = np.hanning(n_fft + 1)[:-1]  # periodic Hann, same as librosa
    frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop_length][:n_frames]
    spec = np.fft.rfft(frames * window, n=n_fft, axis=-1)
    return (np.abs(spec) ** 2).astype(np.float32)


def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Triangular mel filters ``(n_mels, 1 + n_fft/2)``, rows normalised to sum 1.

    HTK mel scale (``2595 * log10(1 + f/700)``).  Triangles are built over the
    continuous FFT bin frequencies rather than over floored bin indices: with
    128 filters on 201 bins the lowest triangles are narrower than one bin, and
    index-based construction leaves them empty (which would silently drop the
    low-frequency band).  Any row that is still empty gets a one-hot at its own
    bin so that no band is dead.

    The normalisation is a scale choice: the paper's ``melW`` is learnable, so
    only the initialisation is affected.
    """
    fmax = sample_rate / 2.0 if fmax is None else fmax
    n_freq = 1 + n_fft // 2
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = np.asarray(mel_to_hz(mel_pts), dtype=np.float64)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freq)

    fb = np.zeros((n_mels, n_freq), dtype=np.float64)
    for m in range(n_mels):
        lower, center, upper = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if not (lower < center < upper):
            continue
        rising = (fft_freqs - lower) / (center - lower)
        falling = (upper - fft_freqs) / (upper - center)
        fb[m] = np.clip(np.minimum(rising, falling), 0.0, None)

    dead = np.where(fb.sum(axis=1) <= 0.0)[0]
    for m in dead:
        # triangle narrower than one bin and sitting between two bins:
        # put the weight on the bin nearest to the triangle centre
        nearest = int(round(hz_pts[m + 1] / (sample_rate / 2.0) * (n_freq - 1)))
        fb[m, min(max(nearest, 0), n_freq - 1)] = 1.0

    row_sums = fb.sum(axis=1, keepdims=True)
    fb /= np.maximum(row_sums, EPS)
    return fb.astype(np.float32)


def log_mel(
    wav: np.ndarray,
    cfg: AudioConfig = DEFAULT,
    mel_w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``(T, D) = (250, 128)`` log-mel features.

    Implements ``M = log(melW · STFT(x)^2)`` from paper eq. (1); ``mel_w`` lets
    a caller pass learnable weights, otherwise the fixed mel bank is used.
    The last STFT frame is dropped so that ``center=True`` still yields 250.
    """
    power = stft_power(wav, cfg.n_fft, cfg.hop_length, cfg.center, cfg.pad_mode)
    if power.shape[0] != cfg.n_frames + 1:
        raise ValueError(f"expected {cfg.n_frames + 1} frames, got {power.shape[0]}")
    mel_w = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax) \
        if mel_w is None else mel_w
    mel = power @ mel_w.T  # (n_frames, n_mels)
    mel = np.maximum(mel, EPS)
    logmel = np.log(mel).astype(np.float32)
    logmel = logmel[: cfg.n_frames]  # drop the last frame -> exactly 250
    return logmel


# ------------------------------------------------------------- augmentation


def spec_augment(
    logmel: np.ndarray,
    n_masks: int = 2,
    time_mask: int = 20,
    freq_mask: int = 10,
    rng: Optional[np.random.Generator] = None,
    fill: Optional[float] = None,
) -> np.ndarray:
    """SpecAugment on ``(T, D)``; train-time only, mel branch only.

    Paper 4.2: 2 masks total, up to 20 time frames and 10 frequency bands.
    Masked entries are filled with the sample mean (or ``fill``).
    """
    if n_masks <= 0:
        return logmel
    rng = rng if rng is not None else np.random.default_rng()
    out = logmel.copy()
    T, D = out.shape
    value = float(np.mean(logmel)) if fill is None else float(fill)
    for _ in range(n_masks):
        w = int(rng.integers(0, time_mask + 1))
        if w:
            t0 = int(rng.integers(0, max(1, T - w + 1)))
            out[t0 : t0 + w, :] = value
        h = int(rng.integers(0, freq_mask + 1))
        if h:
            d0 = int(rng.integers(0, max(1, D - h + 1)))
            out[:, d0 : d0 + h] = value
    return out
