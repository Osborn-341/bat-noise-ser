"""Tests for the StackedConv1D frontend (stage 1, T1.4).

The critical checks are the stride table (40,000 -> 250) and the impulse
alignment with the log-mel branch: if padding/stride are off by one stage, the
two branches are silently shifted against each other and the model still
trains -- just worse.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch as th  # noqa: E402

from ser.features import AudioConfig, log_mel  # noqa: E402
from ser.frontend import (  # noqa: E402
    N_SAMPLES,
    StackedConv1D,
    TARGET_D,
    TARGET_T,
    conv1d_out_len,
)


def test_length_table():
    assert StackedConv1D.length_table(40000) == [40000, 20000, 10000, 5000, 2500, 250]


def test_single_stage_formula():
    assert conv1d_out_len(40000, 3, 2, 1) == 20000
    assert conv1d_out_len(2500, 25, 10, 12) == 250
    # the off-by-one trap: 2500 with stride 5 would be 500, not 250
    assert conv1d_out_len(2500, 5, 5, 2) == 500


def test_output_shape():
    model = StackedConv1D().eval()
    with th.no_grad():
        out = model(th.randn(2, 1, N_SAMPLES))
    assert out.shape == (2, 1, TARGET_T, TARGET_D)


def test_wrong_input_length_raises():
    model = StackedConv1D().eval()
    with th.no_grad(), pytest.raises(RuntimeError):
        model(th.randn(1, 1, 32000))


def test_wrong_channel_layout_raises():
    model = StackedConv1D().eval()
    with pytest.raises(ValueError):
        model(th.randn(1, N_SAMPLES))  # missing channel dim


def test_impulse_alignment_with_log_mel():
    """A click at 0.5 s must land on the same frame in both branches."""
    cfg = AudioConfig()
    wav = np.zeros(N_SAMPLES, dtype=np.float32)
    wav[8000] = 1.0

    mel = log_mel(wav, cfg)                      # (250, 128) numpy reference
    mel_energy = mel.sum(axis=1)
    mel_peak = int(np.argmax(mel_energy))

    model = StackedConv1D().eval()
    with th.no_grad():
        conv = model(th.from_numpy(wav)[None, None, :]).squeeze()  # (250, 128)
    # abs().sum() rather than sum(): conv outputs carry mixed signs, and a plain
    # sum would cancel them randomly
    conv_energy = conv.abs().sum(dim=1).numpy()
    conv_peak = int(np.argmax(conv_energy))

    assert mel_peak == 50, f"expected frame 50 for a click at 0.5 s, got {mel_peak}"
    assert abs(conv_peak - mel_peak) <= 1, (conv_peak, mel_peak)


def test_gradients_reach_every_parameter():
    model = StackedConv1D()
    out = model(th.randn(2, 1, N_SAMPLES))
    out.square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert th.isfinite(p.grad).all(), f"non-finite grad for {name}"
