"""Tests for audio preprocessing (stage 1, T1.3).

Covers the three things that are easy to get wrong and expensive to discover
later: STFT frame count, crop/pad bookkeeping, and SpecAugment scope.
"""

import os

import numpy as np
import pandas as pd
import pytest

from ser.features import (
    DEFAULT,
    AudioConfig,
    crop_or_pad,
    load_wav,
    log_mel,
    mel_filterbank,
    spec_augment,
    stft_power,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "CREMA-D")


def test_frame_count_matches_target():
    """center=True gives 251 frames; dropping the last one gives 250."""
    cfg = AudioConfig()
    x = np.zeros(cfg.n_samples, dtype=np.float32)
    power = stft_power(x, cfg.n_fft, cfg.hop_length, center=True)
    assert power.shape == (cfg.n_frames + 1, cfg.n_freq) == (251, 201)

    mel = log_mel(x, cfg)
    assert mel.shape == (250, 128)


def test_center_false_gives_248():
    cfg = AudioConfig(center=False)
    x = np.zeros(cfg.n_samples, dtype=np.float32)
    power = stft_power(x, cfg.n_fft, cfg.hop_length, center=False)
    assert power.shape[0] == 248


def test_logmel_is_finite_on_silence():
    """clamp before log: silence must not produce -inf."""
    cfg = AudioConfig()
    mel = log_mel(np.zeros(cfg.n_samples, dtype=np.float32), cfg)
    assert np.isfinite(mel).all()
    assert mel.max() < 0  # log of a value < 1 is negative


def test_logmel_shape_on_real_clip():
    cfg = AudioConfig()
    t = np.arange(cfg.n_samples) / cfg.sample_rate
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    mel = log_mel(x, cfg)
    assert mel.shape == (250, 128)
    assert mel.dtype == np.float32
    # a pure tone must show up as a peak somewhere above the first bin
    assert mel.mean(axis=0).argmax() > 0


def test_crop_pad_long_center_and_random():
    rng = np.random.default_rng(0)
    x = np.arange(50000, dtype=np.float32)
    out, info = crop_or_pad(x, 40000, mode="center")
    assert len(out) == 40000
    assert info == {"start": 5000, "valid": 40000, "pad": 0}
    assert out[0] == 5000

    out2, info2 = crop_or_pad(x, 40000, mode="random", rng=rng)
    assert len(out2) == 40000
    assert 0 <= info2["start"] <= 10000
    assert info2["valid"] + info2["pad"] == 40000
    assert info2["start"] + info2["valid"] <= len(x)


def test_crop_pad_short_is_padded_with_zeros():
    x = np.ones(18000, dtype=np.float32)
    out, info = crop_or_pad(x, 40000, mode="center")
    assert len(out) == 40000
    assert info == {"start": 0, "valid": 18000, "pad": 22000}
    assert np.all(out[:18000] == 1)
    assert np.all(out[18000:] == 0)


def test_crop_pad_rejects_bad_mode():
    with pytest.raises(ValueError):
        crop_or_pad(np.zeros(10, dtype=np.float32), 40000, mode="left")


def test_mel_filterbank_properties():
    fb = mel_filterbank(16000, 400, 128)
    assert fb.shape == (128, 201)
    assert (fb >= 0).all()
    # no dead bands: every one of the 128 filters carries energy
    assert (fb.sum(axis=1) > 0).all()
    np.testing.assert_allclose(fb.sum(axis=1), np.ones(128), rtol=1e-5)

    # filters must move towards higher frequencies.  argmax is not reliable
    # here: adjacent filters can share a bin (128 filters over 201 bins), so we
    # compare the centre of mass instead.
    freqs = np.linspace(0, 8000, fb.shape[1])
    com = (fb * freqs).sum(axis=1) / fb.sum(axis=1)
    assert np.all(np.diff(com) >= -1e-6)
    assert com[0] < com[-1]
    assert com[-1] > 7000


def test_spec_augment_is_bounded_and_deterministic():
    rng = np.random.default_rng(0)
    mel = np.zeros((250, 128), dtype=np.float32)
    a = spec_augment(mel, n_masks=2, time_mask=20, freq_mask=10,
                     rng=np.random.default_rng(1), fill=np.nan)
    b = spec_augment(mel, n_masks=2, time_mask=20, freq_mask=10,
                     rng=np.random.default_rng(1), fill=np.nan)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "same rng must give the same masks"

    changed = int(np.isnan(a).sum())
    assert changed > 0
    assert changed <= 2 * (20 * 128 + 10 * 250)

    # zero masks is a no-op
    assert spec_augment(mel, n_masks=0, rng=rng) is mel


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "manifest.csv")),
                    reason="manifest not built")
def test_manifest_bookkeeping_matches_files():
    man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    assert (man["valid"] + man["pad"] == 40000).all()
    assert (man["start"] + man["valid"] <= man["n_orig"]).all()

    for r in man.head(5).itertuples(index=False):
        wav = load_wav(os.path.join(DATA, r.path.replace("/", os.sep)))
        assert len(wav) == r.n_orig
        clip, info = crop_or_pad(wav, 40000, mode="center")
        assert info["start"] == r.start
        assert info["pad"] == r.pad
        assert len(clip) == 40000
