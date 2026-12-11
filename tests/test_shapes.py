"""Shapes, parameter tensor shapes and gradient sanity (stage 0A-2).

Every assertion here corresponds to a row of the shape table in the manual.
"""

import torch

from model import (
    BAT,
    BATConfig,
    BlockAttention,
    CrossBlockAttention,
    FCCE,
    blockify,
    stage_shapes,
    unblockify,
)


def tiny_cfg(**kw) -> BATConfig:
    base = dict(
        in_chans=3,
        num_classes=10,
        img_size=(32, 32),
        dims=(16, 32),
        depths=(1, 1),
        heads=(2, 4),
        block_sizes=((8, 8), (4, 4)),
        ffn_factor=2,
        cross_mode="alternate",
        use_fcce=True,
    )
    base.update(kw)
    return BATConfig(**base)


def test_stage_shapes():
    cfg = tiny_cfg()
    # (T, D, numblocks, hw); T = W = 32, D = H = 32
    assert stage_shapes(cfg) == [(32, 32, 16, 64), (16, 16, 16, 16)]


def test_forward_shape():
    model = BAT(tiny_cfg()).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_non_square_input():
    # H=16, W=32 -> T=32, D=16; blocks (8,8) then (4,4)
    model = BAT(tiny_cfg(img_size=(16, 32), dims=(16, 32), block_sizes=((8, 8), (4, 4)))).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 16, 32))
    assert out.shape == (2, 10)


def test_all_cross_modes_run():
    for mode in ("off", "alternate", "parallel"):
        model = BAT(tiny_cfg(cross_mode=mode)).eval()
        with torch.no_grad():
            out = model(torch.randn(1, 3, 32, 32))
        assert out.shape == (1, 10), mode


def test_block_attention_weight_shapes():
    dim, heads, bh, bd = 16, 2, 8, 8
    m = BlockAttention(dim, heads, bh, bd)
    # nn.Linear(in, out).weight is (out, in)
    assert m.qkv.weight.shape == (3 * dim, dim)
    assert m.proj.weight.shape == (dim, dim)
    assert m.rpb.shape == ((2 * bh - 1) * (2 * bd - 1), heads)


def test_cross_block_weight_shapes():
    dim, bh, bd, nb = 16, 8, 8, 16
    m = CrossBlockAttention(dim, bh, bd, num_blocks=nb, cout=1)
    hw = bh * bd
    assert m.qkv.weight.shape == (3 * hw, hw)
    assert m.proj.weight.shape == (1, hw)  # Linear(hw, 1)


def test_fcce_weight_shapes():
    dim = 16
    m = FCCE(dim)
    assert m.qkv.weight.shape == (3 * dim, dim)
    assert m.proj.weight.shape == (dim, dim)
    assert m.ce.weight.shape == (dim, dim)


def test_head_weight_shape():
    cfg = tiny_cfg()
    model = BAT(cfg)
    assert model.head.weight.shape == (cfg.num_classes, cfg.dims[-1])


def test_blockify_roundtrip_non_square():
    x = torch.randn(2, 3, 12, 8)
    v = blockify(x, 4, 4)
    y = unblockify(v, 2, 3, 12, 8, 4, 4)
    assert torch.equal(x, y)


def test_backward_gradients_finite():
    model = BAT(tiny_cfg())
    out = model(torch.randn(2, 3, 32, 32))
    loss = out.square().mean()
    loss.backward()
    grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    assert grads, "no parameters with requires_grad"
    for name, g in grads:
        assert g is not None, f"no grad for {name}"
        assert torch.isfinite(g).all(), f"non-finite grad for {name}"


def test_forward_when_channel_freq_time_all_differ():
    """Regression: C != D and C != T.

    A Linear accidentally applied to the last axis of ``(B, C, T, D)`` either
    crashes here or -- worse -- runs silently when ``C == D``.  This config
    makes all three sizes distinct (C=16, D=24, T=48).
    """
    cfg = tiny_cfg(img_size=(24, 48), dims=(16, 32), block_sizes=((8, 8), (4, 4)))
    model = BAT(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 24, 48))
    assert out.shape == (2, 10)


def test_state_dict_roundtrip_is_exact():
    """Backbone of the checkpoint save/resume flow (stage 0A-4)."""
    import io

    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = BAT(cfg).eval()
    x = torch.randn(2, 3, 32, 32)

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)

    clone = BAT(cfg).eval()
    clone.load_state_dict(torch.load(buf, weights_only=True))

    with torch.no_grad():
        torch.testing.assert_close(model(x), clone(x), atol=0, rtol=0)
