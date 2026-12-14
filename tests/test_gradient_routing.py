"""Tests for end-to-end gradient routing, per-group clipping, and enc_res_ce_weight."""

from __future__ import annotations

import copy

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.losses import signal_mse
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, load
from lpap.runtime.run import RunConfig
from lpap.surrogate import SurrogateConfig
from lpap.train import GradClipConfig, LPAPTask, TrainConfig, clip_param_groups, lossy_tier_forward


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        transform_blocks=2,
        restorer_blocks=(1, 1, 1),
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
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


def _has_nonzero_grad(module: torch.nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())


def _has_zero_or_no_grad(module: torch.nn.Module) -> bool:
    return all(p.grad is None or p.grad.abs().sum().item() == 0 for p in module.parameters())


def test_gradient_routing_and_enc_res_ce() -> None:
    torch.manual_seed(1)
    model = _tiny_model()
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(2))

    cfg_base = TrainConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        schedule="constant",
        ema_decay=0.0,
        weight_decay=0.0,
        beta2=0.95,
        grad_clip=GradClipConfig.uniform(0.0),
        enc_res_ce_weight=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task_base = LPAPTask(model, cfg_base, dataset, device=torch.device("cpu"))
    assert list(task_base.surrogates.parameters())  # learnable τ

    task_enc = LPAPTask(
        model,
        TrainConfig(**{**cfg_base.__dict__, "enc_res_ce_weight": 0.01}),
        dataset,
        init_weights=copy.deepcopy(task_base.weights()),
        device=torch.device("cpu"),
    )

    # 1. L_rec alone must not leak any gradient into resolvers or SoftLPAP τ.
    mixes = task_base.transform.materialize_mixes()
    energy = task_base.transform(signals, mixes=mixes)
    spec = task_base.lossy_specs[0]
    out = lossy_tier_forward(
        energy,
        task_base.geometries[spec.name],
        surrogate=task_base.surrogates[spec.name],
        resolver=task_base.resolvers[spec.name],
        run_resolver=task_base.resolvers[spec.name],
        run_restorer=task_base.restorers[spec.name],
        run_inverse=lambda e: task_base.transform.inverse(e, mixes=mixes),
    )
    signal_mse(out.recon, signals).backward()
    assert _has_nonzero_grad(task_base.transform)
    assert _has_nonzero_grad(task_base.restorers)
    assert _has_zero_or_no_grad(task_base.resolvers)
    assert _has_zero_or_no_grad(task_base.surrogates)

    # 2. Joint total trains all families; enc_res_ce_weight > 0 changes only transform grads.
    task_base.optimizer.zero_grad(set_to_none=True)
    loss_base, m_base = task_base.compute_batch_loss(signals)
    loss_base.backward()
    assert "loss/enc_res_ce" not in m_base
    assert "loss/surr_ce" in m_base
    for mod in (
        task_base.transform,
        task_base.surrogates,
        task_base.resolvers,
        task_base.restorers,
    ):
        assert _has_nonzero_grad(mod)
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)

    loss_enc, m_enc = task_enc.compute_batch_loss(signals)
    loss_enc.backward()
    assert "loss/enc_res_ce" in m_enc
    assert float(m_enc["loss/enc_res_ce_weighted"]) == pytest.approx(0.01 * float(m_enc["loss/enc_res_ce"]), rel=1e-5)
    expected_share = float(m_enc["loss/enc_res_ce_weighted"]) / (
        float(m_enc["loss/rec"]) + float(m_enc["loss/enc_res_ce_weighted"])
    )
    assert float(m_enc["loss/enc_res_ce_share"]) == pytest.approx(expected_share, rel=1e-5)

    tx_diff = sum(
        (p1.grad - p2.grad).abs().sum().item()
        for p1, p2 in zip(task_base.transform.parameters(), task_enc.transform.parameters(), strict=True)
        if p1.grad is not None and p2.grad is not None
    )
    assert tx_diff > 0.0

    for mod_base, mod_enc in (
        (task_base.surrogates, task_enc.surrogates),
        (task_base.resolvers, task_enc.resolvers),
        (task_base.restorers, task_enc.restorers),
    ):
        for p1, p2 in zip(mod_base.parameters(), mod_enc.parameters(), strict=True):
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)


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


def test_enc_res_ce_weight_validation() -> None:
    with pytest.raises(ConfigError, match="enc_res_ce_weight"):
        load(TrainConfig, "train", overrides={"enc_res_ce_weight": -0.001})
    with pytest.warns(UserWarning, match="enc_res_ce_weight"):
        load(TrainConfig, "train", overrides={"enc_res_ce_weight": 0.05})


def test_surr_ce_updates_tau_not_energizer() -> None:
    torch.manual_seed(5)
    model = _tiny_model()
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(6))
    cfg = TrainConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        schedule="constant",
        ema_decay=0.0,
        weight_decay=0.0,
        beta2=0.95,
        grad_clip=GradClipConfig.uniform(0.0),
        enc_res_ce_weight=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task = LPAPTask(model, cfg, dataset, device=torch.device("cpu"))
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
