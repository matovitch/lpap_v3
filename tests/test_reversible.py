"""Unit tests for ReversibleTransform (exact invertibility, nonlinearity, volume preservation, fp32)."""

from __future__ import annotations

import torch

from lpap.reversible import AdditiveCouplingPair, OrthogonalMix, ReversibleTransform


def test_orthogonal_mix_is_exact_orthogonal_at_init_and_after_perturbation() -> None:
    torch.manual_seed(0)
    mix = OrthogonalMix(16, learnable=True)
    x = torch.randn(8, 16)

    # Step 0: Q = Q0, norm-preserving and delocalized.
    q0 = mix.matrix()
    assert torch.allclose(q0.T @ q0, torch.eye(16), atol=1e-5)
    y0 = mix(x)
    assert torch.allclose(y0.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(mix.inverse(y0), x, atol=1e-5)

    # After arbitrary skew_param update: still exact orthogonal.
    with torch.no_grad():
        mix.skew_param.copy_(torch.randn_like(mix.skew_param) * 0.5)
    q1 = mix.matrix()
    assert torch.allclose(q1.T @ q1, torch.eye(16), atol=1e-5)
    assert not torch.allclose(q1, q0, atol=1e-2)
    y1 = mix(x, q=q1)
    assert torch.allclose(mix.inverse(y1, q=q1), x, atol=1e-5)


def test_reversible_transform_exact_inverse_nonlinear_and_volume_preserving() -> None:
    torch.manual_seed(7)
    d = 16
    tx = ReversibleTransform(d, block_count=3, d_ff=32, input_offset=0.5)
    x = torch.rand(6, d)  # [0, 1] image-like signals

    # Step 0: centered orthogonal delocalization + exact identity round-trip.
    e0 = tx(x)
    assert torch.allclose(e0.norm(dim=-1), (x - 0.5).norm(dim=-1), atol=1e-5)
    assert not torch.allclose(e0, x, atol=1e-2)
    assert torch.allclose(tx.inverse(e0), x, atol=1e-5)
    # Uniform 0.5 image maps to exact 0 energy at step 0 (eliminates DC bias).
    assert torch.allclose(tx(torch.full((2, d), 0.5)), torch.zeros(2, d), atol=1e-6)

    # Perturb every learnable weight (coupling MLPs, orthogonal mixes, bias).
    with torch.no_grad():
        for p in tx.parameters():
            p.add_(torch.randn_like(p) * 0.15)

    mixes = tx.materialize_mixes()
    e = tx(x, mixes=mixes)
    x_rec = tx.inverse(e, mixes=mixes)
    assert torch.allclose(x_rec, x, atol=1e-5)

    # Genuinely nonlinear (superposition fails).
    x1, x2 = x[:2], x[2:4]
    assert not torch.allclose(tx(x1 + x2, mixes=mixes), tx(x1, mixes=mixes) + tx(x2, mixes=mixes), atol=1e-2)

    # Volume-preserving: |det J_T(x)| == 1.
    sample = x[0]
    jac = torch.autograd.functional.jacobian(lambda v: tx(v.unsqueeze(0), mixes=mixes).squeeze(0), sample)
    torch.testing.assert_close(torch.linalg.det(jac).abs(), torch.tensor(1.0), atol=1e-4, rtol=1e-4)


def test_reversible_transform_mix_reuse_matches_standalone_gradients() -> None:
    torch.manual_seed(11)
    tx_a = ReversibleTransform(16, block_count=2, d_ff=32)
    tx_b = ReversibleTransform(16, block_count=2, d_ff=32)
    tx_b.load_state_dict(tx_a.state_dict())
    with torch.no_grad():
        for pa, pb in zip(tx_a.parameters(), tx_b.parameters(), strict=True):
            delta = torch.randn_like(pa) * 0.1
            pa.add_(delta)
            pb.add_(delta)

    x = torch.randn(4, 16)
    noise = torch.randn(4, 16) * 0.1

    mixes = tx_a.materialize_mixes()
    ea = tx_a(x, mixes=mixes)
    ra = tx_a.inverse(ea + noise, mixes=mixes)
    (ra - x).square().mean().backward()

    eb = tx_b(x)
    rb = tx_b.inverse(eb + noise)
    (rb - x).square().mean().backward()

    assert torch.allclose(ra, rb, atol=1e-6)
    for pa, pb in zip(tx_a.parameters(), tx_b.parameters(), strict=True):
        assert pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5)


def test_additive_coupling_pair_zero_init_identity() -> None:
    pair = AdditiveCouplingPair(16, d_ff=32)
    x = torch.randn(4, 16)
    assert torch.equal(pair(x), x)
    assert torch.equal(pair.inverse(x), x)
