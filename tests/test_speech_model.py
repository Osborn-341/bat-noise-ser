"""Tests for the six-layer speech BAT (stage 1, T1.6).

The layer-spec test encodes Table 3 mechanically: per-layer window, number of
blocks, hidden size, heads and the per-stage cross-block C_out.  A silent
mismatch here (e.g. integer halving 125 -> 62) shows up as a reshape error only
much later, so it is pinned down explicitly.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch as th  # noqa: E402

from ser.model import (  # noqa: E402
    BATSpeech,
    SpeechBAT,
    SpeechConfig,
    SpeechDownsample,
    compute_layer_specs,
    next_len,
    num_blocks,
)


def test_odd_downsample_formula():
    assert next_len(125) == 63
    assert next_len(63) == 32
    assert next_len(32) == 16
    # the integer-halving trap
    assert 125 // 2 == 62 != next_len(125)


def test_num_blocks_requires_divisibility():
    assert num_blocks(125, 64, 25, 8) == 40
    with pytest.raises(ValueError):
        num_blocks(125, 64, 7, 8)


def test_layer_specs_match_table3():
    specs = compute_layer_specs(SpeechConfig())
    got = [
        (s["T"], s["D"], (s["bh"], s["bd"]), s["num_blocks"], s["hw"], s["dim"], s["heads"], s["cout"])
        for s in specs
    ]
    want = [
        (125, 64, (25, 8), 40, 200, 96, 4, 1),
        (125, 64, (5, 16), 100, 80, 96, 4, 1),
        (63, 32, (9, 8), 28, 72, 192, 8, 2),
        (63, 32, (7, 8), 36, 56, 192, 8, 2),
        (32, 16, (8, 4), 16, 32, 384, 12, 4),
        (32, 16, (4, 4), 32, 16, 384, 12, 4),
    ]
    assert got == want


def test_downsample_shapes_and_order():
    ds = SpeechDownsample(96, 192).eval()
    with th.no_grad():
        out = ds(th.randn(2, 96, 125, 64))
    assert out.shape == (2, 192, 63, 32)

    ds2 = SpeechDownsample(192, 384).eval()
    with th.no_grad():
        out2 = ds2(th.randn(2, 192, 63, 32))
    assert out2.shape == (2, 384, 32, 16)


def test_backbone_output_shape():
    model = SpeechBAT(SpeechConfig()).eval()
    with th.no_grad():
        out = model(th.randn(2, 96, 125, 64))
    assert out.shape == (2, 6)
    assert model.head.weight.shape == (6, 384)


def test_cross_block_cout_per_stage():
    model = SpeechBAT(SpeechConfig())
    for i, layer in enumerate(model.layers):
        spec = model.specs[i]
        if i % 2 == 1:  # cross-block layers
            assert layer.cross_attn is not None, f"layer {i} should be cross-block"
            assert layer.cross_attn.cout == spec["cout"]
            assert layer.cross_attn.hw == spec["hw"]
            assert layer.cross_attn.nb == spec["num_blocks"]
        else:
            assert layer.block_attn is not None, f"layer {i} should be block attention"


def test_backbone_gradients_finite():
    model = SpeechBAT(SpeechConfig())
    out = model(th.randn(2, 96, 125, 64))
    out.square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert th.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_end_to_end_waveform_to_logits():
    model = BATSpeech().eval()
    with th.no_grad():
        logits = model(th.randn(1, 1, 40000))
    assert logits.shape == (1, 6)


def test_parameter_budget_is_reported(capsys):
    """No hard threshold: print the count so it is visible in the test log."""
    model = BATSpeech()
    total = sum(p.numel() for p in model.parameters())
    print(f"\nBAT-speech parameters: {total:,} (~{total * 4 / 1e6:.2f} Mb fp32)")
    assert total > 0
