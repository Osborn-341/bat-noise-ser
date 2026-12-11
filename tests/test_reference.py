"""Reference tests for stage 0A-1.

Each attention module is compared against a deliberately naive, loop-based
implementation written directly from the paper's description.  The modules'
LayerNorm is replaced by ``Identity`` in these tests: normalization is not the
thing under test, the indexing / axis logic is.

Also contains the five convention checks:
1. token order inside a block (row-major over T then D)
2. RPB index vs brute force
3. cross-block reshape mapping
4. gate broadcast (constant along D and along the block's tokens)
5. blockify -> unblockify round trip
"""

import torch
import torch.nn as nn

from model import (
    BlockAttention,
    CrossBlockAttention,
    FCCE,
    blockify,
    pair_index,
    unblockify,
)


def make_plain(module):
    """double precision + LayerNorm disabled, so the loop version can match."""
    module = module.double()
    module.norm = nn.Identity()
    return module


# --------------------------------------------------------------- reference


def naive_block_attention(x: torch.Tensor, m: BlockAttention) -> torch.Tensor:
    N, hw, C = x.shape
    heads, bh, bd = m.heads, m.bh, m.bd
    hd = C // heads
    scale = hd ** -0.5
    W, b = m.qkv.weight, m.qkv.bias
    q = x @ W[:C].T + b[:C]
    k = x @ W[C : 2 * C].T + b[C : 2 * C]
    v = x @ W[2 * C :].T + b[2 * C :]
    out = torch.zeros_like(x)
    for n in range(N):
        for i in range(hw):
            ti, di = divmod(i, bd)
            for head in range(heads):
                sl = slice(head * hd, (head + 1) * hd)
                scores = []
                for j in range(hw):
                    tj, dj = divmod(j, bd)
                    r = (ti - tj + bh - 1) * (2 * bd - 1) + (di - dj + bd - 1)
                    scores.append((q[n, i, sl] * k[n, j, sl]).sum() * scale + m.rpb[r, head])
                w = torch.softmax(torch.stack(scores), dim=0)
                acc = torch.zeros(hd, dtype=x.dtype)
                for j in range(hw):
                    acc = acc + w[j] * v[n, j, sl]
                out[n, i, sl] = acc
    return out @ m.proj.weight.T + m.proj.bias


def naive_cross_block(x: torch.Tensor, m: CrossBlockAttention) -> torch.Tensor:
    assert m.cout == 1
    N, hw, C = x.shape
    B, nb = N // m.nb, m.nb
    scale = hw ** -0.5
    W, b = m.qkv.weight, m.qkv.bias
    out = torch.zeros_like(x)
    for bi in range(B):
        xc = torch.stack([x[bi * nb + i].mean(dim=-1) for i in range(nb)])  # (nb, hw)
        q = xc @ W[:hw].T + b[:hw]
        k = xc @ W[hw : 2 * hw].T + b[hw : 2 * hw]
        v = xc @ W[2 * hw :].T + b[2 * hw :]
        a = torch.softmax((q @ k.T) * scale, dim=-1)
        o = a @ v  # (nb, hw)
        g = torch.sigmoid(o @ m.proj.weight.T + m.proj.bias)  # (nb, 1)
        for i in range(nb):
            out[bi * nb + i] = x[bi * nb + i] * g[i]
    return out


def naive_fcce(x: torch.Tensor, m: FCCE, alpha: float) -> torch.Tensor:
    B, C, T, D = x.shape
    fc = x.mean(dim=3)  # (B, C, T)
    h = fc.transpose(1, 2)  # (B, T, C)
    W, b = m.qkv.weight, m.qkv.bias
    q = h @ W[:C].T + b[:C]
    k = h @ W[C : 2 * C].T + b[C : 2 * C]
    v = h @ W[2 * C :].T + b[2 * C :]
    scale = C ** -0.5  # heads == 1 in FCCE
    a = torch.softmax((q @ k.transpose(1, 2)) * scale, dim=-1)
    o = a @ v  # (B, T, C)
    y = o @ m.proj.weight.T + m.proj.bias
    y = torch.sigmoid(y @ m.ce.weight.T + m.ce.bias)  # (B, T, C)
    gate = (alpha * y).transpose(1, 2).unsqueeze(-1)  # (B, C, T, 1)
    return x * gate


# ------------------------------------------------------------------- tests


def test_block_attention_matches_reference():
    torch.manual_seed(0)
    m = make_plain(BlockAttention(4, heads=1, bh=3, bd=3))
    x = torch.randn(8, 9, 4, dtype=torch.float64)
    got = m(x)
    want = naive_block_attention(x, m)
    torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)


def test_block_attention_matches_reference_multihead():
    torch.manual_seed(1)
    m = make_plain(BlockAttention(8, heads=2, bh=2, bd=3))
    x = torch.randn(6, 6, 8, dtype=torch.float64)
    torch.testing.assert_close(m(x), naive_block_attention(x, m), atol=1e-10, rtol=1e-9)


def test_cross_block_matches_reference():
    torch.manual_seed(2)
    m = make_plain(CrossBlockAttention(4, bh=3, bd=3, num_blocks=4, cout=1))
    x = torch.randn(8, 9, 4, dtype=torch.float64)
    torch.testing.assert_close(m(x), naive_cross_block(x, m), atol=1e-10, rtol=1e-9)


def test_fcce_matches_reference():
    torch.manual_seed(3)
    m = make_plain(FCCE(4, heads=1, alpha=1.0))
    x = torch.randn(2, 4, 6, 6, dtype=torch.float64)
    torch.testing.assert_close(m(x), naive_fcce(x, m, 1.0), atol=1e-10, rtol=1e-9)


# ------------------------------------------------ convention check #1: order


def test_token_order_is_row_major_over_t_then_d():
    B, C, T, D, bh, bd = 1, 1, 6, 6, 3, 3
    x = torch.zeros(B, C, T, D)
    for t in range(T):
        for d in range(D):
            x[0, 0, t, d] = 100 * t + d

    v = blockify(x, bh, bd)  # (B*nb, hw, C)
    nbt, nbd = T // bh, D // bd
    for bi in range(nbt * nbd):
        for p in range(bh * bd):
            dt, dd = divmod(p, bd)
            t = (bi // nbd) * bh + dt
            d = (bi % nbd) * bd + dd
            assert v[bi, p, 0].item() == 100 * t + d


# --------------------------------------------------- convention check #2: rpb


def test_rpb_index_matches_brute_force():
    bh, bd = 3, 4
    idx = pair_index(bh, bd)
    assert idx.shape == (bh * bd, bh * bd)
    assert idx.min().item() == 0
    assert idx.max().item() == (2 * bh - 1) * (2 * bd - 1) - 1
    for i in range(bh * bd):
        for j in range(bh * bd):
            ti, di = divmod(i, bd)
            tj, dj = divmod(j, bd)
            want = (ti - tj + bh - 1) * (2 * bd - 1) + (di - dj + bd - 1)
            assert idx[i, j].item() == want


# -------------------------------------------- convention check #3: reshape


def test_cross_block_reshape_keeps_batch_and_channel_axis():
    B, nb, hw, cout = 2, 4, 9, 2
    z = torch.arange(B * nb * hw * cout, dtype=torch.float64).reshape(B * nb, hw, cout)
    r = z.reshape(B, nb, hw, cout).permute(0, 3, 1, 2).reshape(B * cout, nb, hw)
    for b in range(B):
        for c in range(cout):
            for i in range(nb):
                for p in range(hw):
                    assert r[b * cout + c, i, p].item() == z[b * nb + i, p, c].item()


# ------------------------------------------------------------- check #4: gate


def test_cross_block_gate_is_scalar_per_block():
    torch.manual_seed(4)
    m = CrossBlockAttention(4, bh=3, bd=3, num_blocks=4, cout=1).double()
    x = torch.rand(8, 9, 4, dtype=torch.float64) + 0.5
    out = m(x)
    ratio = out / x
    for n in range(ratio.shape[0]):
        assert ratio[n].max() - ratio[n].min() < 1e-10


def test_fcce_gate_does_not_depend_on_d():
    torch.manual_seed(5)
    m = FCCE(4).double()
    x = torch.rand(2, 4, 6, 6, dtype=torch.float64) + 0.5
    out = m(x)
    ratio = out / x
    for b in range(2):
        for c in range(4):
            for t in range(6):
                row = ratio[b, c, t]
                assert row.max() - row.min() < 1e-10


# -------------------------------------------------------------- check #5: undo


def test_blockify_unblockify_roundtrip():
    torch.manual_seed(6)
    for shape, (bh, bd) in [
        ((2, 3, 6, 6), (3, 3)),
        ((1, 2, 12, 8), (4, 4)),
        ((2, 3, 12, 6), (6, 3)),
    ]:
        x = torch.randn(*shape)
        B, C, T, D = shape
        assert torch.equal(unblockify(blockify(x, bh, bd), B, C, T, D, bh, bd), x)


# ------------------------------------------------------ FCCE hand computation


def test_fcce_compress_hand_values():
    D, T, B, C = 6, 5, 2, 4
    m = FCCE(C)
    # x[t, d] = d  ->  mean = (D-1)/2 for every t
    x1 = torch.arange(D, dtype=torch.float64).view(1, 1, 1, D).expand(B, C, T, D).clone()
    want1 = torch.full((B, C, T), (D - 1) / 2, dtype=torch.float64)
    torch.testing.assert_close(m.compress(x1), want1)

    # x[t, d] = 10t + d  ->  mean = 10t + (D-1)/2
    t = torch.arange(T, dtype=torch.float64).view(1, 1, T, 1)
    x2 = (10 * t + torch.arange(D, dtype=torch.float64).view(1, 1, 1, D)).expand(B, C, T, D).clone()
    want2 = (10 * torch.arange(T, dtype=torch.float64).view(1, 1, T) + (D - 1) / 2).expand(B, C, T)
    torch.testing.assert_close(m.compress(x2), want2)
