"""Unit tests for Pre-Norm ResMLPs and matched orthogonal initialization."""

from __future__ import annotations

import torch

from lpap.resmlp import ResMLP, tie_orthogonal_init


def test_identity_resmlp_is_exact_identity_at_init() -> None:
    torch.manual_seed(0)
    net = ResMLP(32, block_count=3, d_ff=64)
    x = torch.randn(4, 32)
    assert torch.equal(net(x), x)


def test_projected_resmlp_is_norm_preserving_and_ties_to_identity() -> None:
    enc = ResMLP(32, block_count=3, d_ff=64, projected=True)
    dec = ResMLP(32, block_count=2, d_ff=64, projected=True)
    tie_orthogonal_init(enc, dec, seed=123)

    x = torch.randn(8, 32)
    e = enc(x)
    # Fully delocalized orthogonal transform: preserves norms without coordinate identity.
    assert torch.allclose(e.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(e, x, atol=1e-2)
    # Exact round-trip identity at step 0 (up to fp32 rounding).
    assert torch.allclose(dec(e), x, atol=1e-5)

    # Deterministic given the same seed.
    enc2 = ResMLP(32, block_count=1, d_ff=64, projected=True)
    dec2 = ResMLP(32, block_count=1, d_ff=64, projected=True)
    tie_orthogonal_init(enc2, dec2, seed=123)
    assert torch.equal(enc2(x), e)
    assert torch.allclose(dec2(enc2(x)), x, atol=1e-5)
