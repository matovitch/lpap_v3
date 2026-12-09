"""Stage A tests for Pre-Norm ResMLPs and causally conditioned additive LifterStack."""

from __future__ import annotations

import pytest
import torch

from lpap.resmlp import LifterStack, ResMLP, tie_orthogonal_init, tie_pca_orthogonal_init


def test_identity_resmlp_is_exact_identity_at_init() -> None:
    torch.manual_seed(0)
    net = ResMLP(32, block_count=3, d_ff=64)
    x = torch.randn(4, 32)
    assert torch.equal(net(x), x)
    with pytest.raises(ValueError, match="d_in == d_model"):
        ResMLP(32, block_count=1, d_ff=64, d_in=64, zero_output_head=False)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ResMLP(32, block_count=1, d_ff=64, projected=True, zero_output_head=True)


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


def test_tie_pca_orthogonal_init_emits_permuted_pca_and_inverts_exactly() -> None:
    d = 32
    gen = torch.Generator().manual_seed(0)
    u = torch.empty((d, d), dtype=torch.float32)
    torch.nn.init.orthogonal_(u, generator=gen)
    mean = torch.randn(d, generator=gen)

    enc = ResMLP(d, block_count=2, d_ff=64, projected=True)
    dec = ResMLP(d, block_count=2, d_ff=64, projected=True)
    perm = tie_pca_orthogonal_init(enc, dec, mean=mean, components=u, seed=42)

    assert torch.equal(perm.sort().values, torch.arange(d))
    assert not torch.equal(perm, torch.arange(d))

    x = torch.randn(8, d, generator=gen) + mean
    z = (x - mean) @ u
    e = enc(x)
    # Emits exact randomly permuted centered PCA coordinates and inverts to x.
    assert torch.allclose(e, z[:, perm], atol=1e-5)
    assert torch.allclose(dec(e), x, atol=1e-5)
    # Zero energy decodes to dataset mean; truncated energy decodes to centered PCA truncation.
    assert torch.allclose(dec(torch.zeros_like(e)), mean.expand_as(x), atol=1e-5)
    e_trunc = e.clone()
    e_trunc[:, 8:] = 0.0
    expected_trunc = mean + e_trunc @ u[:, perm].T
    assert torch.allclose(dec(e_trunc), expected_trunc, atol=1e-5)
    # Internal hidden representation is isotropically rotated, not raw PCA.
    assert enc.in_proj is not None
    hidden = enc.in_proj(x)
    assert torch.allclose(hidden.norm(dim=-1), (x - mean).norm(dim=-1), atol=1e-5)
    assert not torch.allclose(hidden, z, atol=1e-2)

    # Deterministic given same seed; distinct permutation for a different seed.
    enc2 = ResMLP(d, block_count=1, d_ff=64, projected=True)
    dec2 = ResMLP(d, block_count=1, d_ff=64, projected=True)
    perm2 = tie_pca_orthogonal_init(enc2, dec2, mean=mean, components=u, seed=42)
    assert torch.equal(perm2, perm)
    assert torch.equal(enc2(x), e)
    perm3 = tie_pca_orthogonal_init(enc2, dec2, mean=mean, components=u, seed=43)
    assert not torch.equal(perm3, perm)

    # rotate_hidden=False keeps internal hidden space directly in ordered PCA while emitting the same permuted PCA.
    enc_dir = ResMLP(d, block_count=2, d_ff=64, projected=True)
    dec_dir = ResMLP(d, block_count=2, d_ff=64, projected=True)
    perm_dir = tie_pca_orthogonal_init(enc_dir, dec_dir, mean=mean, components=u, seed=42, rotate_hidden=False)
    assert torch.equal(perm_dir, perm)
    assert enc_dir.in_proj is not None and dec_dir.in_proj is not None
    assert torch.allclose(enc_dir.in_proj(x), z, atol=1e-5)
    assert torch.allclose(enc_dir(x), z[:, perm], atol=1e-5)
    assert torch.allclose(dec_dir.in_proj(enc_dir(x)), z, atol=1e-5)
    assert torch.allclose(dec_dir(enc_dir(x)), x, atol=1e-5)


def test_zero_output_head_is_exact_zero_at_init_and_learns() -> None:
    torch.manual_seed(0)
    delta = ResMLP(32, block_count=2, d_ff=64, d_in=64, zero_output_head=True)
    x = torch.randn(4, 64)
    y = delta(x)
    assert torch.equal(y, torch.zeros(4, 32))

    # Step 0: head receives nonzero grad; after 1 optimizer step, block weights receive nonzero grad.
    opt = torch.optim.SGD(delta.parameters(), lr=0.1)
    target = torch.randn(4, 32)
    (delta(x) - target).square().mean().backward()
    assert delta.out_head is not None and delta.out_head.weight.grad is not None
    assert delta.out_head.weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()

    (delta(x) - target).square().mean().backward()
    assert delta.blocks[0].fc2.weight.grad is not None
    assert delta.blocks[0].fc2.weight.grad.abs().sum() > 0


def test_lifter_stack_prefixes_match_base_at_init() -> None:
    torch.manual_seed(0)
    stack = LifterStack(("c8", "c16", "c24", "ll"), (3, 2, 1, 1), d_model=32, d_ff=64)
    renderer = ResMLP(32, block_count=2, d_ff=64, projected=True)
    tie_orthogonal_init(stack.base_lifter, renderer, seed=7)

    residuals = [torch.randn(4, 32) for _ in range(4)]
    prefixes = stack(residuals)
    assert len(prefixes) == 4
    # Base lifter is orthogonal transform of r_0 (inverted by matched renderer), and every delta is exact zero.
    assert torch.allclose(prefixes[0].norm(dim=-1), residuals[0].norm(dim=-1), atol=1e-5)
    assert torch.allclose(renderer(prefixes[0]), residuals[0], atol=1e-5)
    for p in prefixes[1:]:
        assert torch.equal(p, prefixes[0])


def test_lifter_stack_causal_conditioning_and_live_gradients() -> None:
    torch.manual_seed(0)
    d_model = 32
    stack = LifterStack(("c8", "c16", "c24", "ll"), (2, 1, 1, 1), d_model=d_model, d_ff=64)
    # Give every zero-init projection non-zero weights so conditioning and grads are active.
    with torch.no_grad():
        for module in stack.modules():
            if isinstance(module, torch.nn.Linear) and module.weight.abs().sum() == 0:
                module.weight.normal_(std=0.05)

    r_base = [torch.randn(4, d_model) for _ in range(4)]
    p_base = stack(r_base)

    # Strict causality: perturbing r_j for j > k leaves prefixes[0..k] bitwise identical.
    for k in range(3):
        r_perturbed = list(r_base)
        for j in range(k + 1, 4):
            r_perturbed[j] = torch.randn_like(r_base[j])
        p_perturbed = stack(r_perturbed)
        for i in range(k + 1):
            assert torch.equal(p_perturbed[i], p_base[i])

    # Conditioning dependence: changing r_0 changes the delta_1 increment itself (not just the skip).
    r_alt0 = [torch.randn_like(r_base[0]), *r_base[1:]]
    p_alt0 = stack(r_alt0)
    delta1_base = p_base[1] - p_base[0]
    delta1_alt0 = p_alt0[1] - p_alt0[0]
    assert not torch.allclose(delta1_base, delta1_alt0)

    # Live gradient through e_{k-1} conditioning path (not detached):
    # subtracting p_grad[0] cancels the additive skip, leaving only delta_1([p_grad[0], r_1]).
    r_grad = [r.detach().clone().requires_grad_(True) for r in r_base]
    p_grad = stack(r_grad)
    delta1_only = p_grad[1] - p_grad[0]
    delta1_only.square().mean().backward()
    assert r_grad[0].grad is not None and r_grad[0].grad.abs().sum() > 0
    delta1_proj = stack.lifters["c16"].input_proj
    assert isinstance(delta1_proj, torch.nn.Linear) and delta1_proj.weight.grad is not None
    # Both halves of input_proj ([e_{k-1}, r_k]) receive gradients.
    assert delta1_proj.weight.grad[:, :d_model].abs().sum() > 0
    assert delta1_proj.weight.grad[:, d_model:].abs().sum() > 0
