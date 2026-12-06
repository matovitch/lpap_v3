"""Stage A tests for codec gradient routing (§2): exact forward & detached-param STE."""

from __future__ import annotations

import pytest
import torch

from lpap.codec import decoded_energy, frontend, resolver_through, surrogate_through
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import dib_entropy_bits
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
