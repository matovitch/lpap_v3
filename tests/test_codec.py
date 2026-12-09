"""Stage A tests for codec gradient routing (§2): exact forward & detached-param STE."""

from __future__ import annotations

import pytest
import torch

from lpap.codec import decoded_energy, frontend, resolver_through, surrogate_through
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import dib_entropy_bits, probe_ce
from lpap.lpap import ExactCode, exact_code
from lpap.resolver import Resolver, ResolverConfig
from lpap.surrogate import Surrogate, SurrogateConfig


def _tiny_pair() -> PairGeometry:
    return PairGeometry(PairSpec("c8_k4", bucket_count=8, k_max=4, permutation_seed=17), value_count=32)


def test_frontend_exact_forward_and_ste_gradient() -> None:
    torch.manual_seed(0)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = Surrogate(geom, SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2))
    logits = surrogate_through(surrogate, tokens)
    inputs = frontend(tokens, code, geom, logits)

    assert torch.equal(inputs.amplitudes.detach(), code.amplitudes)
    expected_w = torch.nn.functional.one_hot(code.dibs, geom.k_max).float()
    assert torch.equal(inputs.dib_weights.detach(), expected_w)

    loss = inputs.amplitudes.square().sum() + inputs.dib_weights.square().sum()
    loss.backward()
    assert energy.grad is not None and energy.grad.abs().sum() > 0
    assert all(p.grad is None for p in surrogate.parameters())


def test_resolver_through_detaches_resolver_params() -> None:
    torch.manual_seed(1)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = Surrogate(geom, SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2))
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2))
    logits = surrogate_through(surrogate, tokens)
    inputs = frontend(tokens, code, geom, logits)
    probe_logits = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, probe_logits, geom)

    dec_e.square().mean().backward()
    assert energy.grad is not None and energy.grad.abs().sum() > 0
    assert all(p.grad is None for p in surrogate.parameters())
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


def test_resolver_rms_scale_invariance_and_zero_safe() -> None:
    torch.manual_seed(3)
    geom = _tiny_pair()
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2)).eval()
    amplitudes = torch.randn(4, geom.bucket_count) + 0.5
    dibs = torch.randint(0, geom.k_max, (4, geom.bucket_count))
    dib_weights = torch.nn.functional.one_hot(dibs, geom.k_max).float()

    base = resolver(amplitudes, dib_weights)
    scaled = resolver(amplitudes * 10.0, dib_weights)
    assert torch.allclose(base, scaled, atol=1e-4)

    zeros = torch.zeros(2, geom.bucket_count, requires_grad=True)
    zero_out = resolver(zeros, dib_weights[:2])
    assert torch.isfinite(zero_out).all()
    zero_out.square().mean().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()


def test_resolver_enriched_inputs_features_gradients_and_zero_safe() -> None:
    torch.manual_seed(4)
    geom = _tiny_pair()
    energy = torch.randn(4, 32, requires_grad=True)
    tokens = geom.fold(energy)
    code = exact_code(energy, geom, use_triton=False)

    surrogate = Surrogate(geom, SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2))
    resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, enriched_inputs=True))

    # Verify exact forward occupancy, geometric-mean margin, and signed/unsigned lane contrast.
    inputs_hard = frontend(tokens.detach(), code, geom, logits=None)
    amp_f = inputs_hard.amplitudes.float()
    a_sq = amp_f.square()
    rms = a_sq.mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    normed = amp_f / rms
    rich = resolver._compute_rich_features(amp_f, a_sq, rms, normed, inputs_hard.dib_weights)
    assert rich.shape == (4, geom.bucket_count, 10)
    buckets = torch.arange(geom.bucket_count)
    log_a = 0.5 * torch.log(a_sq + 1e-6)
    for b_idx in range(4):
        lanes = (buckets - code.dibs[b_idx]) % geom.bucket_count
        log_gmean = float(log_a[b_idx].mean().item())
        for slot in range(geom.bucket_count):
            same = lanes == lanes[slot]
            expected_occ = float(same.sum().item())
            expected_log_occ = torch.log1p(torch.tensor(expected_occ)).item()
            expected_inv_occ = 1.0 / expected_occ
            expected_lane_mean_sq = float(a_sq[b_idx, same].mean().item())
            expected_lane_rel = (
                0.5 * torch.log(torch.tensor((a_sq[b_idx, slot].item() + 1e-6) / (expected_lane_mean_sq + 1e-6))).item()
            )
            expected_lane_mean_n = float(normed[b_idx, same].mean().item())
            expected_signed_diff = torch.asinh(
                torch.tensor((normed[b_idx, slot].item() - expected_lane_mean_n) / 0.1)
            ).item()
            assert rich[b_idx, slot, 5].item() == pytest.approx(log_a[b_idx, slot].item() - log_gmean, abs=1e-5)
            assert rich[b_idx, slot, 6].item() == pytest.approx(expected_log_occ, abs=1e-5)
            assert rich[b_idx, slot, 7].item() == pytest.approx(expected_inv_occ, abs=1e-5)
            assert rich[b_idx, slot, 8].item() == pytest.approx(expected_lane_rel, abs=1e-5)
            assert rich[b_idx, slot, 9].item() == pytest.approx(expected_signed_diff, abs=1e-5)

    # Opposite-sign collision in the same lane produces strong opposite-sign contrast, whereas
    # equal same-sign amplitudes produce zero contrast.
    dibs_pair = torch.zeros(2, geom.bucket_count, dtype=torch.long)
    dibs_pair[:, 1] = 1  # buckets 0 and 1 both come from lane 0
    w_pair = torch.nn.functional.one_hot(dibs_pair, geom.k_max).float()
    a_pair = torch.ones(2, geom.bucket_count)
    a_pair[1, 1] = -1.0  # row 0: (+1, +1) same-sign; row 1: (+1, -1) opposite-sign
    rms_pair = a_pair.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    rich_pair = resolver._compute_rich_features(a_pair, a_pair.square(), rms_pair, a_pair / rms_pair, w_pair)
    assert rich_pair[0, 0, 9].item() == pytest.approx(0.0, abs=1e-5)
    assert rich_pair[0, 1, 9].item() == pytest.approx(0.0, abs=1e-5)
    assert rich_pair[1, 0, 9].item() > 2.5
    assert rich_pair[1, 1, 9].item() == pytest.approx(-rich_pair[1, 0, 9].item(), abs=1e-5)
    assert rich_pair[1, 0, 7].item() == pytest.approx(0.5, abs=1e-5)
    assert rich_pair[1, 2, 7].item() == pytest.approx(1.0, abs=1e-5)

    # Zero-init guarantees step-0 enriched Resolver matches the baseline identically.
    base_resolver = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, enriched_inputs=False))
    base_resolver.load_state_dict(
        {k: v for k, v in resolver.state_dict().items() if not k.startswith(("bucket.", "rich_features."))},
        strict=True,
    )
    assert torch.allclose(
        resolver(inputs_hard.amplitudes, inputs_hard.dib_weights),
        base_resolver(inputs_hard.amplitudes, inputs_hard.dib_weights),
        atol=1e-6,
    )

    # _compute_rich_features is detached from (amplitudes, dib_weights) so nonlinear/STE
    # derivatives cannot explode energizer gradients during resolver_through, while res_ce
    # still trains both bucket embeddings and rich_features from zero-init.
    logits = surrogate_through(surrogate, tokens)
    inputs = frontend(tokens, code, geom, logits)
    amp_req = inputs.amplitudes.float()
    a_sq_req = amp_req.square()
    rms_req = a_sq_req.mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    rich_req = resolver._compute_rich_features(amp_req, a_sq_req, rms_req, amp_req / rms_req, inputs.dib_weights)
    assert not rich_req.requires_grad

    # Enable non-zero enriched weights and confirm resolver_through still routes clean grads
    # to energy without leaking into any resolver parameter.
    with torch.no_grad():
        resolver.bucket.weight.normal_(std=0.05)
        resolver.rich_features[-1].weight.normal_(std=0.05)
    probe_logits = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, probe_logits, geom)
    dec_e.square().mean().backward()
    assert energy.grad is not None and torch.isfinite(energy.grad).all() and energy.grad.abs().sum() > 0
    assert all(p.grad is None for p in resolver.parameters())

    # res_ce updates both zero-init bucket embeddings and rich_features output layer at step 0.
    fresh = Resolver(geom, ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, enriched_inputs=True))
    fresh_logits = fresh(inputs_hard.amplitudes, inputs_hard.dib_weights)
    probe_ce(fresh_logits, code).backward()
    assert fresh.bucket.weight.grad is not None and fresh.bucket.weight.grad.abs().sum() > 0
    assert fresh.rich_features[-1].weight.grad is not None and fresh.rich_features[-1].weight.grad.abs().sum() > 0

    # Zero amplitudes stay finite with finite gradients.
    zeros = torch.zeros(2, geom.bucket_count, requires_grad=True)
    zero_out = resolver(zeros, inputs_hard.dib_weights[:2])
    assert torch.isfinite(zero_out).all()
    zero_out.square().mean().backward()
    assert zeros.grad is not None and torch.isfinite(zeros.grad).all()


def test_resolver_enriched_backward_compat_config() -> None:
    from lpap.runtime.config import from_dict, load_model

    assert load_model().resolver.enriched_inputs is True
    legacy = from_dict(ResolverConfig, {"hidden_dim": 16, "layer_count": 1, "head_count": 2})
    assert legacy.enriched_inputs is None
    geom = _tiny_pair()
    legacy_resolver = Resolver(geom, legacy)
    assert not hasattr(legacy_resolver, "bucket")
    assert not hasattr(legacy_resolver, "rich_features")
