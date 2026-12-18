"""Tests for end-to-end gradient routing, per-group clipping, and surrogate isolation."""

from __future__ import annotations

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.losses import probe_ce, signal_mse
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.surrogate import SurrogateConfig
from lpap.train import GradClipConfig, LPAPTask, LRConfig, TrainConfig, clip_param_groups, lossy_tier_forward


def _tiny_model(*, share_graph: bool = True) -> ModelConfig:
    return ModelConfig(
        value_count=64,
        input_offset=0.5,
        transform_blocks=2,
        restorer_blocks=(1, 1, 1),
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(
            hidden_dim=16,
            layer_count=1,
            head_count=2,
            mp_before=1,
            mp_after=1,
            mp_hidden_dim=8,
            share_graph=share_graph,
        ),
        pairs=(
            PairSpec("c8_k4", bucket_count=8, k_max=4, permutation_seed=11),
            PairSpec("c16_k4", bucket_count=16, k_max=4, permutation_seed=22),
            PairSpec("c32_k4", bucket_count=32, k_max=4, permutation_seed=33),
            PairSpec("lossless", bucket_count=64, k_max=1),
        ),
    )


def _tiny_dataset() -> ImageSet:
    gen = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (64, 1, 8, 8), dtype=torch.uint8, generator=gen)
    return ImageSet(raw, "cpu")


def _tiny_run() -> RunConfig:
    return RunConfig(
        name="tiny",
        steps=10,
        budget_minutes=5.0,
        log_every=5,
        validate_every=5,
        checkpoint_every=10,
        upload_every=10,
    )


def _tiny_cfg() -> TrainConfig:
    return TrainConfig(
        batch_size=8,
        lr=LRConfig.uniform(1e-3),
        warmup_steps=0,
        min_lr_ratio=0.1,
        schedule="constant",
        ema_decay=0.0,
        weight_decay=0.0,
        beta2=0.95,
        grad_clip=GradClipConfig.uniform(0.0),
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )


def _has_nonzero_grad(module: torch.nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())


def _has_zero_or_no_grad(module: torch.nn.Module) -> bool:
    return all(p.grad is None or p.grad.abs().sum().item() == 0 for p in module.parameters())


def test_gradient_routing_isolates_rec_res_and_surr() -> None:
    torch.manual_seed(1)
    model = _tiny_model(share_graph=True)
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(2))
    task = LPAPTask(model, _tiny_cfg(), dataset, device=torch.device("cpu"))
    shared_graph = task.modules.shared_graph
    assert shared_graph is not None

    # 1. L_rec alone must not leak any gradient into resolvers, shared_graph, or SoftLPAP τ.
    mixes = task.transform.materialize_mixes()
    energy = task.transform(signals, mixes=mixes)
    spec = task.lossy_specs[0]
    out = lossy_tier_forward(
        energy,
        task.geometries[spec.name],
        surrogate=task.surrogates[spec.name],
        resolver=task.resolvers[spec.name],
        run_resolver=task.resolvers[spec.name],
        run_restorer=task.restorers[spec.name],
        run_inverse=lambda e: task.transform.inverse(e, mixes=mixes),
    )
    signal_mse(out.recon, signals).backward()
    assert _has_nonzero_grad(task.transform)
    assert _has_nonzero_grad(task.restorers)
    assert _has_zero_or_no_grad(task.resolvers)
    assert _has_zero_or_no_grad(shared_graph)
    assert _has_zero_or_no_grad(task.surrogates)

    # 2. res_ce alone trains only resolvers + shared_graph (not transform, restorers, or surrogates).
    task.optimizer.zero_grad(set_to_none=True)
    energy = task.transform(signals, mixes=mixes)
    out = lossy_tier_forward(
        energy,
        task.geometries[spec.name],
        surrogate=task.surrogates[spec.name],
        resolver=task.resolvers[spec.name],
        run_resolver=task.resolvers[spec.name],
        run_restorer=task.restorers[spec.name],
        run_inverse=lambda e: task.transform.inverse(e, mixes=mixes),
    )
    probe_ce(out.res_logits_det, out.code).backward()
    assert _has_nonzero_grad(task.resolvers)
    assert _has_nonzero_grad(shared_graph)
    assert _has_zero_or_no_grad(task.transform)
    assert _has_zero_or_no_grad(task.restorers)
    assert _has_zero_or_no_grad(task.surrogates)

    # 3. Joint total trains every module family cleanly with finite gradients.
    task.optimizer.zero_grad(set_to_none=True)
    loss, metrics = task.compute_batch_loss(signals)
    loss.backward()
    assert "loss/surr_ce" in metrics
    assert "loss/res_ce" in metrics
    for mod in (task.transform, task.surrogates, task.resolvers, shared_graph, task.restorers):
        assert _has_nonzero_grad(mod)
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)


def test_per_group_grad_clip_isolates_groups() -> None:
    p_tx = torch.nn.Parameter(torch.zeros(4))
    p_rest = torch.nn.Parameter(torch.zeros(4))
    p_surr = torch.nn.Parameter(torch.zeros(4))
    p_res = torch.nn.Parameter(torch.zeros(4))
    p_tx.grad = torch.tensor([0.1, 0.0, 0.0, 0.0])
    p_rest.grad = torch.tensor([0.15, 0.0, 0.0, 0.0])
    p_surr.grad = torch.tensor([0.5, 0.0, 0.0, 0.0])
    p_res.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])

    clip = GradClipConfig(transform=0.05, restorer=0.2, surr=0.0, res=0.2)
    metrics = clip_param_groups(
        {"transform": [p_tx], "restorer": [p_rest], "surr": [p_surr], "res": [p_res]},
        max_norm=clip,
    )
    assert torch.allclose(p_tx.grad, torch.tensor([0.05, 0.0, 0.0, 0.0]))
    assert torch.allclose(p_rest.grad, torch.tensor([0.15, 0.0, 0.0, 0.0]))
    assert torch.allclose(p_surr.grad, torch.tensor([0.5, 0.0, 0.0, 0.0]))  # 0.0 disables clipping
    assert torch.allclose(p_res.grad, torch.tensor([0.2, 0.0, 0.0, 0.0]))
    assert float(metrics["grad_norm/transform"]) == pytest.approx(0.1)
    assert float(metrics["grad_norm/restorer"]) == pytest.approx(0.15)
    assert float(metrics["grad_norm/surr"]) == pytest.approx(0.5)
    assert float(metrics["grad_norm/res"]) == pytest.approx(10.0)
    assert float(metrics["grad_norm"]) == pytest.approx((0.1**2 + 0.15**2 + 0.5**2 + 10.0**2) ** 0.5)


def test_surr_ce_updates_tau_not_transform() -> None:
    torch.manual_seed(5)
    model = _tiny_model()
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(6))
    task = LPAPTask(model, _tiny_cfg(), dataset, device=torch.device("cpu"))
    mixes = task.transform.materialize_mixes()
    energy = task.transform(signals, mixes=mixes)
    spec = task.lossy_specs[0]
    out = lossy_tier_forward(
        energy,
        task.geometries[spec.name],
        surrogate=task.surrogates[spec.name],
        resolver=task.resolvers[spec.name],
        run_resolver=task.resolvers[spec.name],
        run_restorer=task.restorers[spec.name],
        run_inverse=lambda e: task.transform.inverse(e, mixes=mixes),
    )
    task.optimizer.zero_grad(set_to_none=True)
    out.surr_ce.backward()
    assert _has_nonzero_grad(task.surrogates)
    assert _has_zero_or_no_grad(task.transform)
    assert _has_zero_or_no_grad(task.resolvers)
    assert _has_zero_or_no_grad(task.restorers)


def test_surrogate_tau_min_clamps_effective_tau() -> None:
    from lpap.geometry import PairGeometry
    from lpap.surrogate import SoftLPAPSurrogate

    geom = PairGeometry(PairSpec("c8_k4", 8, 4, 11), 64)
    surr = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), tau_min=(0.02,), grad_scale=0.2), compile_step=False)
    with torch.no_grad():
        surr.log_tau.fill_(-10.0)
    assert float(surr.tau.detach()) == pytest.approx(0.02, rel=1e-6)


def test_forward_split_matches_two_pass_surrogate_bitwise() -> None:
    torch.manual_seed(11)
    from lpap.geometry import PairGeometry
    from lpap.losses import soft_lpap_ce
    from lpap.lpap import exact_code
    from lpap.surrogate import SoftLPAPSurrogate

    geom = PairGeometry(PairSpec("c8_k4", 8, 4, 11), 64)
    surr = SoftLPAPSurrogate(geom, SurrogateConfig(tau=(0.05,), grad_scale=0.2), compile_step=False)
    energy = torch.randn(6, 64)
    tokens0 = geom.fold(energy)
    code = exact_code(energy, geom)
    w_rec = torch.randn(6, geom.bucket_count, geom.class_count)

    # Reference two-pass forward + backward.
    t_ref = tokens0.clone().requires_grad_(True)
    surr.zero_grad(set_to_none=True)
    s_ste_ref = surr(t_ref, train_tau=False)
    s_tau_ref = surr(t_ref.detach(), train_tau=True)
    ((s_ste_ref * w_rec).sum() + soft_lpap_ce(s_tau_ref, code)).backward()
    g_tok_ref = t_ref.grad.clone()
    g_tau_ref = surr.log_tau.grad.clone()

    # Single-pass forward_split + backward.
    t_split = tokens0.clone().requires_grad_(True)
    surr.zero_grad(set_to_none=True)
    s_ste, s_tau = surr.forward_split(t_split)
    assert torch.equal(s_ste, s_ste_ref)
    assert torch.equal(s_tau, s_tau_ref)
    ((s_ste * w_rec).sum() + soft_lpap_ce(s_tau, code)).backward()
    assert t_split.grad is not None and surr.log_tau.grad is not None
    assert torch.equal(t_split.grad, g_tok_ref)
    assert torch.equal(surr.log_tau.grad, g_tau_ref)
