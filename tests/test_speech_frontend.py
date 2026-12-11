"""Tests for the speech frontend: mel branch, concat/embed and APE (T1.5).

The important cross-check is ``test_mel_branch_matches_numpy_reference``: the
torch branch and the numpy reference must agree, otherwise training features
and evaluation features quietly differ.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch as th  # noqa: E402

from ser.features import AudioConfig, log_mel  # noqa: E402
from ser.frontend import (  # noqa: E402
    AbsolutePositionEncoding,
    LogMelBranch,
    SpeechFrontend,
)

CFG = AudioConfig()


def make_wave(batch: int = 1, seed: int = 0) -> th.Tensor:
    g = th.Generator().manual_seed(seed)
    t = th.arange(CFG.n_samples, dtype=th.float32) / CFG.sample_rate
    wave = 0.3 * th.sin(2 * math.pi * 220 * t).unsqueeze(0).unsqueeze(0)
    noise = 0.01 * th.randn(batch, 1, CFG.n_samples, generator=g)
    return wave.repeat(batch, 1, 1) + noise


def test_mel_branch_matches_numpy_reference():
    model = LogMelBranch(CFG, learnable=False).eval()
    wav = make_wave(2)

    with th.no_grad():
        got = model(wav)  # (B, 1, 250, 128)
    assert got.shape == (2, 1, 250, 128)

    for b in range(2):
        ref = log_mel(wav[b, 0].numpy(), CFG)  # numpy reference, same parameters
        diff = np.abs(got[b, 0].numpy() - ref)
        # log() amplifies float32 rounding where the mel energy is tiny
        # (d log m = dm / m), so a handful of near-silent bins may differ by
        # ~1e-3.  Everything else must agree tightly, and the outliers must be
        # rare -- if the window, padding or normalisation were wrong, the
        # mismatch would be dense, not 1 cell in 32000.
        assert (diff > 1e-3).mean() < 1e-4, f"{int((diff > 1e-3).sum())} cells exceed 1e-3"
        np.testing.assert_allclose(got[b, 0].numpy(), ref, atol=1e-2, rtol=1e-4)


def test_mel_branch_rejects_wrong_length():
    model = LogMelBranch(CFG, learnable=False).eval()
    with pytest.raises(ValueError):
        model(th.zeros(1, 1, 32000))


def test_frontend_output_shape():
    model = SpeechFrontend(c_mid=96, embed_dim=96).eval()
    with th.no_grad():
        out = model(make_wave(2))
    assert out.shape == (2, 96, 125, 64)


def test_frontend_two_channels_are_used():
    """Both branches must contribute: zeroing either channel changes the embedding."""
    model = SpeechFrontend().eval()
    wav = make_wave(1)
    with th.no_grad():
        mel, conv = model.mel(wav), model.conv(wav)
        both = model.embed(th.cat([mel, conv], dim=1))
        mel_only = model.embed(th.cat([mel, th.zeros_like(conv)], dim=1))
        conv_only = model.embed(th.cat([th.zeros_like(mel), conv], dim=1))
    assert not th.allclose(both, mel_only)
    assert not th.allclose(both, conv_only)


def test_ape_values_and_shape():
    ape = AbsolutePositionEncoding(8, max_len=16)
    x = th.zeros(1, 1, 16, 8)
    out = ape(x)
    assert out.shape == x.shape
    pe = ape.pe
    np.testing.assert_allclose(pe[0, 0::2].numpy(), np.zeros(4), atol=1e-6)
    np.testing.assert_allclose(pe[0, 1::2].numpy(), np.ones(4), atol=1e-6)
    assert not th.allclose(pe[1], pe[2])
    assert pe.abs().max() <= 1.0 + 1e-6


def test_ape_is_additive_before_blocking():
    """APE is the last op of the frontend, so removing it shifts output by PE."""
    model = SpeechFrontend(embed_dim=96).eval()
    wav = make_wave(1)
    with th.no_grad():
        out_with = model(wav)

    saved = model.ape.pe.clone()
    model.ape.pe.zero_()
    with th.no_grad():
        out_without = model(wav)
    model.ape.pe.copy_(saved)

    t = out_with.shape[-2]
    diff = (out_with - out_without)[0, 0]  # (T, D)
    np.testing.assert_allclose(diff.numpy(), saved[:t].numpy(), atol=1e-5)


def test_learnable_mel_receives_gradient():
    model = SpeechFrontend(learnable_mel=True).eval()
    out = model(make_wave(1))
    out.square().mean().backward()
    assert model.mel.mel_w.grad is not None
    assert th.isfinite(model.mel.mel_w.grad).all()
    assert model.mel.mel_w.grad.abs().sum() > 0


def test_spec_augment_only_in_train_mode():
    wav = make_wave(2)
    branch = LogMelBranch(CFG, augment=True)
    branch.train()
    a = branch(wav)
    b = branch(wav)
    assert not th.allclose(a, b), "augmentation must randomise the mel branch in train mode"

    branch.eval()
    c = branch(wav)
    d = branch(wav)
    assert th.allclose(c, d), "no augmentation (and no randomness) in eval mode"


def test_spec_augment_zero_masks_is_identity():
    wav = make_wave(1)
    plain = LogMelBranch(CFG, learnable=False).eval()
    aug = LogMelBranch(CFG, learnable=False, augment=True, n_masks=0).eval()
    assert th.allclose(plain(wav), aug(wav))


def test_mel_normalization_is_exact():
    """Fixed dataset-level stats: affine, invertible, and the documented constants.

    Note: a single synthetic tone is *not* centred by these statistics (it is
    much louder than average speech), so we assert the transform and the
    constants rather than "any input becomes zero-mean".
    """
    wav = make_wave(2)
    plain = LogMelBranch(CFG, learnable=False, normalize=False).eval()
    norm = LogMelBranch(CFG, learnable=False, normalize=True).eval()
    with th.no_grad():
        a, b = plain(wav), norm(wav)

    expected = (a - norm.mel_mean) / norm.mel_std
    assert th.allclose(b, expected, atol=1e-5)
    # affine and invertible
    assert th.allclose(b * norm.mel_std + norm.mel_mean, a, atol=1e-4)
    # defaults come from data/CREMA-D/audio_stats.json (500 centred windows)
    assert abs(float(norm.mel_mean) + 7.1311) < 1e-3
    assert abs(float(norm.mel_std) - 4.1698) < 1e-3
