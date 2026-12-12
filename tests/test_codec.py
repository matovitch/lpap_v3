"""Stage A tests for codec gradient routing (§2): exact forward & detached-param STE."""

from __future__ import annotations

import pytest
import torch

from lpap.codec import decoded_energy, frontend, resolver_through
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import dib_entropy_bits, probe_ce, soft_dib_entropy_bits
from lpap.lpap import ExactCode, exact_code
from lpap.resolver import (
    PerLaneProbeHead,
    Resolver,
    ResolverConfig,
    log_evict_prob,
    sinkhorn_slack_zero,
)
from lpap.surrogate import SoftLPAPSurrogate, SurrogateConfig


def _tiny_pair() -> PairGeometry:
    return PairGeometry(PairSpec("c8_k4", bucket_count=8, k_max=4, permutation_seed=17), value_count=32)


def test_frontend_exact_forward_and_ste_gradient() -> None:
    torch.manual_seed(0)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = SoftLPAPSurrogate(geom, SurrogateConfig())
    assert len(list(surrogate.parameters())) == 1  # learnable log_tau
    logits = surrogate(tokens, train_tau=False)
    inputs = frontend(tokens, code, geom, logits)

    assert torch.equal(inputs.amplitudes.detach(), code.amplitudes)
    expected_w = torch.nn.functional.one_hot(code.dibs, geom.k_max).float()
    assert torch.equal(inputs.dib_weights.detach(), expected_w)

    loss = inputs.amplitudes.square().sum() + inputs.dib_weights.square().sum()
    loss.backward()
    assert energy.grad is not None and energy.grad.abs().sum() > 0
    assert surrogate.log_tau.grad is None  # STE freezes tau


def test_soft_lpap_surrogate_exact_limit_invariance_and_grad_scale() -> None:
    torch.manual_seed(0)
    geom = _tiny_pair()
    energy = torch.randn(8, 32)
    code = exact_code(energy, geom, use_triton=False)
    tokens = geom.fold(energy)

    # Exact LPAP limit at small tau.
    sharp = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(1e-4,), grad_scale=1.0))
    sharp_logits = sharp(tokens)
    assert sharp_logits.shape == (8, geom.bucket_count, geom.class_count)
    assert sharp_logits.argmax(-1).eq(code.local_classes).float().mean().item() > 0.99

    # Probability mass conservation, scale invariance, and sign-flip invariance.
    surr = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), grad_scale=1.0))
    logits = surr(tokens)
    probs = logits.exp()
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)), atol=1e-5)
    assert torch.allclose(surr(tokens * 7.5), logits, atol=1e-4)
    assert torch.allclose(surr(-tokens), logits, atol=1e-6)

    # Decoupled grad_scale preserves forward logits identically while scaling backward grads linearly.
    t_full = tokens.detach().clone().requires_grad_(True)
    t_scaled = tokens.detach().clone().requires_grad_(True)
    t_zero = tokens.detach().clone().requires_grad_(True)
    l_full = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), grad_scale=1.0))(t_full)
    l_scaled = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), grad_scale=0.2))(t_scaled)
    l_zero = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), grad_scale=0.0))(t_zero)
    assert torch.equal(l_full.detach(), l_scaled.detach())
    assert torch.equal(l_full.detach(), l_zero.detach())

    w = torch.randn_like(l_full)
    (l_full * w).sum().backward()
    (l_scaled * w).sum().backward()
    (l_zero * w).sum().backward()
    assert t_full.grad is not None and t_scaled.grad is not None and t_zero.grad is not None
    assert torch.allclose(t_scaled.grad, t_full.grad * 0.2, atol=1e-5, rtol=1e-4)
    assert torch.allclose(t_zero.grad, torch.zeros_like(t_zero.grad), atol=1e-7)

    # Zero input stays finite with finite gradients.
    zeros = torch.zeros(2, geom.bucket_count, geom.probe_count, requires_grad=True)
    z_out = surr(zeros)
    assert torch.isfinite(z_out).all()
    z_out.sum().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()

    # Config and lossless validation.
    with pytest.raises(ValueError, match="tau"):
        SurrogateConfig(tau=(0.0,))
    with pytest.raises(ValueError, match="grad_scale"):
        SurrogateConfig(grad_scale=-0.1)
    lossless = PairGeometry(PairSpec("lossless", bucket_count=32, k_max=1), value_count=32)
    with pytest.raises(ValueError, match="lossless"):
        SoftLPAPSurrogate(lossless, SurrogateConfig())
    assert SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05, 0.03, 0.02)), pair_index=2).tau.detach().item() == (
        pytest.approx(0.02)
    )


def test_resolver_through_detaches_resolver_params() -> None:
    torch.manual_seed(1)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = SoftLPAPSurrogate(geom, SurrogateConfig())
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2))
    logits = surrogate(tokens)
    inputs = frontend(tokens, code, geom, logits)
    probe_logits = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, probe_logits, geom)

    dec_e.square().mean().backward()
    assert energy.grad is not None and energy.grad.abs().sum() > 0
    assert all(p.grad is None for p in resolver.parameters())


def test_decoded_energy_oracle_scatter_matches_exact_code() -> None:
    torch.manual_seed(2)
    geom = _tiny_pair()
    energy = torch.randn(4, 32)
    code = exact_code(energy, geom, use_triton=False)
    inputs = frontend(geom.fold(energy), code, geom, logits=None)
    oracle = torch.nn.functional.one_hot(code.probes, geom.probe_count).float() * 1e3
    dec = decoded_energy(inputs, oracle, geom)
    assert torch.allclose(dec.gather(1, code.sources), code.amplitudes, atol=1e-5)


def test_dib_entropy_bits_bounds() -> None:
    zeros = torch.zeros((2, 8), dtype=torch.long)
    uniform = torch.arange(8, dtype=torch.long).repeat(2, 1)
    dummy = torch.zeros((2, 8))
    const_code = ExactCode(amplitudes=dummy, dibs=zeros, probes=zeros, sources=zeros, local_classes=zeros)
    unif_code = ExactCode(amplitudes=dummy, dibs=uniform, probes=zeros, sources=zeros, local_classes=zeros)
    assert float(dib_entropy_bits(const_code, k_max=8)) == pytest.approx(0.0, abs=1e-6)
    assert float(dib_entropy_bits(unif_code, k_max=8)) == pytest.approx(3.0, abs=1e-5)


def test_soft_dib_entropy_bits_matches_hard_one_hot_and_grads() -> None:
    k_max, probe_count = 4, 2
    # Peaked non-uniform: all mass on dib=0 → H≈0 and matches hard histogram.
    dibs = torch.zeros((2, 4), dtype=torch.long)
    probes = torch.zeros_like(dibs)
    local = dibs * probe_count + probes
    logits = torch.full((*local.shape, k_max * probe_count), -50.0)
    logits.scatter_(-1, local.unsqueeze(-1), 0.0)
    hard = ExactCode(
        amplitudes=torch.zeros_like(dibs, dtype=torch.float32),
        dibs=dibs,
        probes=probes,
        sources=dibs,
        local_classes=local,
    )
    assert float(soft_dib_entropy_bits(logits, k_max, probe_count)) == pytest.approx(
        float(dib_entropy_bits(hard, k_max)), abs=1e-5
    )

    # Soft non-uniform mass so ∂H/∂logits is nonzero (uniform H is a critical point).
    soft_logits = torch.randn(2, 4, k_max * probe_count, requires_grad=True)
    soft_h = soft_dib_entropy_bits(soft_logits, k_max, probe_count)
    soft_h.backward()
    assert soft_logits.grad is not None and torch.isfinite(soft_logits.grad).all()
    assert soft_logits.grad.abs().sum().item() > 0.0


def test_log_evict_prob_accuracy_and_tail_gradients() -> None:
    # Exact check at mu=0, sigma=1, M=1: P(|Z| <= 1) = erf(1/sqrt(2)) ≈ 0.68268949
    m = torch.tensor([1.0, 0.0, 0.01], requires_grad=True)
    mu = torch.tensor([0.0, 100.0, -50.0], requires_grad=True)
    sig = torch.tensor([1.0, 0.02, 0.05], requires_grad=True)
    out = log_evict_prob(m, mu, sig)
    assert out[0].item() == pytest.approx(torch.erf(torch.tensor(1.0 / 2.0**0.5)).log().item(), abs=1e-5)
    assert torch.isfinite(out).all()
    assert (out <= 0.0).all()
    out.sum().backward()
    assert m.grad is not None and torch.isfinite(m.grad).all()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert sig.grad is not None and torch.isfinite(sig.grad).all()


def test_sinkhorn_slack_zero_mass_conservation_and_differentiability() -> None:
    torch.manual_seed(3)
    geom = _tiny_pair()
    energy = torch.randn(4, 32)
    code = exact_code(energy, geom, use_triton=False)
    w_hard = torch.nn.functional.one_hot(code.dibs, geom.k_max).float()
    w_soft = (w_hard + 0.05).softmax(dim=-1).requires_grad_(True)
    score = torch.randn(4, geom.bucket_count, geom.probe_count, requires_grad=True)

    log_q = sinkhorn_slack_zero(score, w_hard, geom.source_lanes(), n_iters=16)
    q = log_q.exp()
    # Every bucket row sums to 1.
    assert torch.allclose(q.sum(dim=-1), torch.ones(4, geom.bucket_count), atol=1e-5)
    # Every (lane, probe) column sum over surviving buckets is <= 1 (exact <= 1 + eps).
    src_idx = geom.source_lanes().reshape(1, -1).expand(4, -1).unsqueeze(-1).expand(4, -1, geom.probe_count)
    weighted = (w_hard.unsqueeze(-1) * q.unsqueeze(-2)).reshape(4, -1, geom.probe_count)
    col_sum = torch.zeros(4, geom.bucket_count, geom.probe_count).scatter_add(1, src_idx, weighted)
    assert (col_sum <= 1.0 + 1e-4).all()

    # Fully differentiable w.r.t. both score and soft dib_weights.
    log_q_soft = sinkhorn_slack_zero(score, w_soft, geom.source_lanes(), n_iters=8)
    (log_q_soft * torch.randn_like(log_q_soft)).sum().backward()
    assert score.grad is not None and torch.isfinite(score.grad).all() and score.grad.abs().sum() > 0
    assert w_soft.grad is not None and torch.isfinite(w_soft.grad).all() and w_soft.grad.abs().sum() > 0


def test_per_lane_probe_head_matches_naive_for_soft_dib_weights() -> None:
    torch.manual_seed(4)
    geom = _tiny_pair()
    head = PerLaneProbeHead(geom, hidden_dim=12)
    h = torch.randn(3, geom.bucket_count, 12, requires_grad=True)
    w = torch.randn(3, geom.bucket_count, geom.k_max).softmax(dim=-1).requires_grad_(True)

    fast = head(h, w)
    # Naive reference: explicit (B, C, K, P) contraction over source_lanes.
    lanes = geom.source_lanes()
    w_ref = head.weight[lanes]  # (C, K, P, d)
    b_ref = head.bias[lanes]  # (C, K, P)
    naive = (w.unsqueeze(-1) * (torch.einsum("bcd,ckpd->bckp", h, w_ref) + b_ref.unsqueeze(0))).sum(dim=2)
    assert torch.allclose(fast, naive, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(fast)
    g_fast = torch.autograd.grad((fast * grad_out).sum(), (h, w, head.weight, head.bias), retain_graph=True)
    g_naive = torch.autograd.grad((naive * grad_out).sum(), (h, w, head.weight, head.bias))
    for gf, gn in zip(g_fast, g_naive, strict=True):
        assert torch.allclose(gf, gn, atol=1e-5, rtol=1e-5)


def test_resolver_features_gradients_zero_safe_and_config_validation() -> None:
    torch.manual_seed(5)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = SoftLPAPSurrogate(geom, SurrogateConfig())
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=8))

    # Verify exact eviction ceiling M_l = min_{j in W(l)} |a_j| and detached _compute_features.
    inputs_hard = frontend(tokens.detach(), code, geom, logits=None)
    amp_f = inputs_hard.amplitudes.float()
    a_sq = amp_f.square()
    rms = a_sq.mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    rich, m_b = resolver._compute_features(amp_f, a_sq, rms, amp_f / rms, inputs_hard.dib_weights)
    assert rich.shape == (4, geom.bucket_count, 16)
    assert not rich.requires_grad and not m_b.requires_grad
    c_count = geom.bucket_count
    for b_idx in range(4):
        for slot in range(c_count):
            lane = (slot - int(code.dibs[b_idx, slot].item())) % c_count
            win_idx = [(lane + k) % c_count for k in range(geom.k_max)]
            expected_m = (a_sq[b_idx, win_idx].amin().item() + 1e-6) ** 0.5
            assert m_b[b_idx, slot].item() == pytest.approx(expected_m, rel=1e-5, abs=1e-6)

    # resolver_through routes finite non-zero grads into energy while leaving all resolver params untouched.
    logits = surrogate(tokens)
    inputs = frontend(tokens, code, geom, logits)
    probe_logits = resolver_through(resolver, inputs)
    assert probe_logits.dtype == torch.float32
    assert torch.allclose(probe_logits.exp().sum(dim=-1), torch.ones(4, c_count), atol=1e-5)
    dec_e = decoded_energy(inputs, probe_logits, geom)
    dec_e.square().mean().backward()
    assert energy.grad is not None and torch.isfinite(energy.grad).all() and energy.grad.abs().sum() > 0
    assert all(p.grad is None for p in resolver.parameters())

    # probe_ce trains every parameter in Resolver; once mu0/log_sig0 differ across probes, evict_scale gets grad too.
    fresh = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=8))
    fresh_logits = fresh(inputs_hard.amplitudes, inputs_hard.dib_weights)
    probe_ce(fresh_logits, code).backward()
    for name, p in fresh.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"missing/non-finite grad for {name}"
    for name in ("mu0", "log_sig0", "log_temp", "probe_head.weight", "bucket.weight"):
        p = dict(fresh.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, f"zero grad for {name}"
    with torch.no_grad():
        fresh.mu0.normal_(std=0.1)
        fresh.log_sig0.add_(torch.randn_like(fresh.log_sig0) * 0.1)
    fresh.zero_grad(set_to_none=True)
    probe_ce(fresh(inputs_hard.amplitudes, inputs_hard.dib_weights), code).backward()
    assert fresh.evict_scale.grad is not None and fresh.evict_scale.grad.abs().sum() > 0

    # Zero amplitudes stay finite with finite gradients.
    zeros = torch.zeros(2, c_count, requires_grad=True)
    zero_out = resolver(zeros, inputs_hard.dib_weights[:2])
    assert torch.isfinite(zero_out).all()
    zero_out.square().mean().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()

    # Config and lossless validation.
    with pytest.raises(ValueError, match="hidden_dim"):
        ResolverConfig(hidden_dim=0, layer_count=1, head_count=2)
    with pytest.raises(ValueError, match="layer_count"):
        ResolverConfig(hidden_dim=16, layer_count=0, head_count=2)
    with pytest.raises(ValueError, match="head_count"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=3)
    with pytest.raises(ValueError, match="sinkhorn_iters"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=-1)
    lossless = PairGeometry(PairSpec("lossless", bucket_count=32, k_max=1), value_count=32)
    with pytest.raises(ValueError, match="lossless"):
        Resolver(lossless, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2))
