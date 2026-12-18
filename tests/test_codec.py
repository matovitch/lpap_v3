"""Stage A tests for codec gradient routing (§2) and Sudoku-Hybrid Resolver invariants."""

from __future__ import annotations

import pytest
import torch

from lpap.codec import decoded_energy, frontend, resolver_through
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import dib_entropy_bits, energy_eff_dim, kept_energy_share, probe_ce, soft_dib_entropy_bits
from lpap.lpap import ExactCode, exact_code
from lpap.resolver import (
    CoordGraph,
    Resolver,
    ResolverConfig,
    rank_sign_features,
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


def test_resolver_through_detaches_resolver_params_and_preserves_amp_invariance() -> None:
    torch.manual_seed(1)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = SoftLPAPSurrogate(geom, SurrogateConfig())
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, mp_hidden_dim=8))
    logits = surrogate(tokens)
    inputs = frontend(tokens, code, geom, logits)

    # Strict amplitude invariance: ∂logits/∂amplitudes == 0, while ∂logits/∂dib_weights != 0.
    a_var = code.amplitudes.detach().clone().requires_grad_(True)
    w_soft = (torch.nn.functional.one_hot(code.dibs, geom.k_max).float() + 0.05).softmax(dim=-1).requires_grad_(True)
    out_check = resolver(a_var, w_soft)
    (out_check * torch.randn_like(out_check)).sum().backward()
    assert a_var.grad is None
    assert w_soft.grad is not None and torch.isfinite(w_soft.grad).all() and w_soft.grad.abs().sum() > 0

    # resolver_through freezes resolver params AND EMA buffers while routing rec grads into energy.
    resolver.zero_grad(set_to_none=True)
    ema_before = resolver.ema_u.clone()
    probe_logits = resolver_through(resolver, inputs)
    assert torch.equal(resolver.ema_u, ema_before)
    dec_e = decoded_energy(inputs, probe_logits, geom)
    dec_e.square().mean().backward()
    assert energy.grad is not None and torch.isfinite(energy.grad).all() and energy.grad.abs().sum() > 0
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


def test_dib_entropy_and_energy_diagnostic_metrics() -> None:
    zeros = torch.zeros((2, 8), dtype=torch.long)
    uniform = torch.arange(8, dtype=torch.long).repeat(2, 1)
    dummy = torch.zeros((2, 8))
    const_code = ExactCode(amplitudes=dummy, dibs=zeros, probes=zeros, sources=zeros, local_classes=zeros)
    unif_code = ExactCode(amplitudes=dummy, dibs=uniform, probes=zeros, sources=zeros, local_classes=zeros)
    assert float(dib_entropy_bits(const_code, k_max=8)) == pytest.approx(0.0, abs=1e-6)
    assert float(dib_entropy_bits(unif_code, k_max=8)) == pytest.approx(3.0, abs=1e-5)

    # Participation ratio: 1 active coord -> 1.0; N equal-variance coords -> N.
    one_hot = torch.zeros(32, 8)
    one_hot[:, 0] = torch.linspace(-1.0, 1.0, 32)
    assert float(energy_eff_dim(one_hot)) == pytest.approx(1.0, abs=1e-5)

    iso = torch.eye(8).repeat(4, 1)
    assert float(energy_eff_dim(iso)) == pytest.approx(8.0, abs=1e-4)

    geom = _tiny_pair()
    e = torch.randn(4, 32)
    code = exact_code(e, geom, use_triton=False)
    ks = float(kept_energy_share(code.amplitudes, e))
    assert 0.0 < ks <= 1.0 + 1e-6


def test_soft_dib_entropy_bits_matches_hard_one_hot_and_grads() -> None:
    k_max, probe_count = 4, 2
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

    soft_logits = torch.randn(2, 4, k_max * probe_count, requires_grad=True)
    soft_h = soft_dib_entropy_bits(soft_logits, k_max, probe_count)
    soft_h.backward()
    assert soft_logits.grad is not None and torch.isfinite(soft_logits.grad).all()
    assert soft_logits.grad.abs().sum().item() > 0.0


def test_rank_sign_features_detached_scale_invariant_and_bounded() -> None:
    a = torch.tensor([[-3.0, 0.5, 0.0, 2.0]], requires_grad=True)
    u, s = rank_sign_features(a)
    assert not u.requires_grad and not s.requires_grad
    assert torch.all((u >= 0.0) & (u <= 1.0))
    assert torch.equal(s, torch.tensor([[-1.0, 1.0, 1.0, 1.0]]))
    # Positive rescaling leaves rank & sign strictly identical.
    u_scaled, s_scaled = rank_sign_features(a * 42.0)
    assert torch.equal(u, u_scaled)
    assert torch.equal(s, s_scaled)
    # Negation of non-zero amplitudes preserves rank and flips sign.
    a_nz = torch.tensor([[-3.0, 0.5, -0.1, 2.0]])
    u_nz, s_nz = rank_sign_features(a_nz)
    u_neg, s_neg = rank_sign_features(-a_nz)
    assert torch.equal(u_nz, u_neg)
    assert torch.equal(s_neg, -s_nz)


def test_sinkhorn_slack_zero_mass_conservation_differentiability_and_zero_iters() -> None:
    torch.manual_seed(3)
    geom = _tiny_pair()
    energy = torch.randn(4, 32)
    code = exact_code(energy, geom, use_triton=False)
    w_hard = torch.nn.functional.one_hot(code.dibs, geom.k_max).float()
    w_soft = (w_hard + 0.05).softmax(dim=-1).requires_grad_(True)
    score = torch.randn(4, geom.bucket_count, geom.probe_count, requires_grad=True)

    # n_iters=0 falls back cleanly to plain log_softmax.
    assert torch.allclose(
        sinkhorn_slack_zero(score, w_hard, geom.source_lanes(), n_iters=0),
        torch.log_softmax(score, dim=-1),
        atol=1e-6,
    )

    log_q = sinkhorn_slack_zero(score, w_hard, geom.source_lanes(), n_iters=16)
    q = log_q.exp()
    assert torch.allclose(q.sum(dim=-1), torch.ones(4, geom.bucket_count), atol=1e-5)
    src_idx = geom.source_lanes().reshape(1, -1).expand(4, -1).unsqueeze(-1).expand(4, -1, geom.probe_count)
    weighted = (w_hard.unsqueeze(-1) * q.unsqueeze(-2)).reshape(4, -1, geom.probe_count)
    col_sum = torch.zeros(4, geom.bucket_count, geom.probe_count).scatter_add(1, src_idx, weighted)
    assert (col_sum <= 1.0 + 1e-4).all()

    log_q_soft = sinkhorn_slack_zero(score, w_soft, geom.source_lanes(), n_iters=8)
    (log_q_soft * torch.randn_like(log_q_soft)).sum().backward()
    assert score.grad is not None and torch.isfinite(score.grad).all() and score.grad.abs().sum() > 0
    assert w_soft.grad is not None and torch.isfinite(w_soft.grad).all() and w_soft.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        dict(hidden_dim=16, layer_count=2, head_count=2, mp_before=1, mp_after=2, mp_hidden_dim=8),
        dict(hidden_dim=16, layer_count=0, head_count=2, mp_before=2, mp_after=0, mp_hidden_dim=8),
        dict(hidden_dim=16, layer_count=1, head_count=2, mp_before=0, mp_after=0, mp_hidden_dim=8),
        dict(hidden_dim=16, layer_count=1, head_count=2, mp_before=1, mp_after=1, sinkhorn_mid_iters=0),
        dict(hidden_dim=16, layer_count=1, head_count=2, mp_before=1, mp_after=1, sinkhorn_iters=0),
    ],
)
def test_resolver_config_ablations_and_shared_graph(cfg_kwargs: dict) -> None:
    torch.manual_seed(5)
    geom = _tiny_pair()
    energy = torch.randn(4, 32)
    code = exact_code(energy, geom, use_triton=False)
    inputs_hard = frontend(geom.fold(energy), code, geom, logits=None)

    cfg = ResolverConfig(**cfg_kwargs)
    shared = CoordGraph(geom.value_count, cfg.hidden_dim)
    res = Resolver(geom, cfg, shared_graph=shared)

    # First train forward initializes EMA (one flag per MP round); eval forward does not mutate EMA.
    assert not bool(res.ema_initialized.any().item())
    logits = res(inputs_hard.amplitudes, inputs_hard.dib_weights)
    assert bool(res.ema_initialized.all().item())
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.allclose(logits.exp().sum(dim=-1), torch.ones(4, geom.bucket_count), atol=1e-5)

    probe_ce(logits, code).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in res.parameters())
    if cfg.mp_before > 0 or cfg.mp_after > 0:
        assert shared.adj_u.grad is not None and shared.adj_u.grad.abs().sum() > 0

    ema_snapshot = res.ema_u.clone()
    res.eval()
    with torch.no_grad():
        eval_logits = res(inputs_hard.amplitudes, inputs_hard.dib_weights)
    assert torch.isfinite(eval_logits).all()
    assert torch.equal(res.ema_u, ema_snapshot)

    # Zero amplitudes stay finite.
    zeros = torch.zeros(2, geom.bucket_count)
    zero_out = res(zeros, inputs_hard.dib_weights[:2])
    assert torch.isfinite(zero_out).all()


def test_resolver_config_validation() -> None:
    with pytest.raises(ValueError, match="hidden_dim"):
        ResolverConfig(hidden_dim=0, layer_count=1, head_count=2)
    with pytest.raises(ValueError, match="layer_count"):
        ResolverConfig(hidden_dim=16, layer_count=-1, head_count=2)
    with pytest.raises(ValueError, match="head_count"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=3)
    with pytest.raises(ValueError, match="mp_before"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, mp_before=-1)
    with pytest.raises(ValueError, match="mp_after"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, mp_after=-1)
    with pytest.raises(ValueError, match="sinkhorn_iters"):
        ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, sinkhorn_iters=-1)
    lossless = PairGeometry(PairSpec("lossless", bucket_count=32, k_max=1), value_count=32)
    with pytest.raises(ValueError, match="lossless"):
        Resolver(lossless, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2))
