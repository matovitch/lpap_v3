"""Stage A tests for end-to-end gradient routing across Phases 2 and 3b."""

from __future__ import annotations

import copy

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.losses import signal_l2
from lpap.pca import PCATeacher
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, load
from lpap.runtime.run import RunConfig
from lpap.stages._common import clip_param_groups, lossy_tier_train_forward
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SurrogateConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        rung_widths=(16, 32, 48, 64),
        lifter_blocks=(2, 1, 1, 1),
        restorer_blocks=(1, 1, 1),
        renderer_blocks=1,
        energizer_blocks=2,
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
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
    return RunConfig(steps=10, budget_minutes=5.0, log_every=5, validate_every=5, checkpoint_every=10, upload_every=10)


def _has_nonzero_grad(module: torch.nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())


def _has_zero_or_no_grad(module: torch.nn.Module) -> bool:
    return all(p.grad is None or p.grad.abs().sum().item() == 0 for p in module.parameters())


def test_phase2_gradient_routing_isolates_surrogate_and_resolver() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    dataset = _tiny_dataset()
    pca = PCATeacher.fit(dataset.iter_train(32), model.rung_widths)
    signals = dataset.sample_train(8, torch.Generator().manual_seed(1))

    cfg = Phase2Config(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task = Phase2Task(model, cfg, dataset, pca, device=torch.device("cpu"))

    # L_rec alone through lossy_tier_train_forward must NOT leak any gradient into surrogates or resolvers.
    residuals, targets = task.teacher.residuals_and_targets(signals)
    prefixes = task.lifters(residuals)
    spec = task.lossy_specs[0]
    out = lossy_tier_train_forward(
        prefixes[-1],
        task.geometries[spec.name],
        surrogate=task.surrogates[spec.name],
        resolver=task.resolvers[spec.name],
        run_surrogate=task.surrogates[spec.name],
        run_resolver=task.resolvers[spec.name],
        run_restorer=task.restorers[spec.name],
        run_renderer=task.renderer,
    )
    signal_l2(out.recon, targets[0]).backward()

    assert _has_nonzero_grad(task.lifters)
    assert _has_nonzero_grad(task.restorers)
    assert _has_nonzero_grad(task.renderer)
    assert _has_zero_or_no_grad(task.surrogates)
    assert _has_zero_or_no_grad(task.resolvers)

    # Full Phase 2 loss gives nonzero finite gradients to all 5 module families.
    task.optimizer.zero_grad(set_to_none=True)
    loss_full, _ = task.compute_batch_loss(signals)
    loss_full.backward()

    for mod in (task.lifters, task.surrogates, task.resolvers, task.restorers, task.renderer):
        assert _has_nonzero_grad(mod)
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)


def test_phase3b_gradient_routing_and_enc_res_ce() -> None:
    torch.manual_seed(1)
    model = _tiny_model()
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(2))

    cfg_base = Phase3bConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
        enc_res_ce_weight=0.0,
    )
    task_base = Phase3bTask(model, cfg_base, dataset, from_scratch=True, device=torch.device("cpu"))
    task_enc = Phase3bTask(
        model,
        Phase3bConfig(**{**cfg_base.__dict__, "enc_res_ce_weight": 0.01}),
        dataset,
        phase3b_weights=copy.deepcopy(task_base.weights()),
        device=torch.device("cpu"),
    )

    # 1. L_rec alone must not touch surrogates or resolvers.
    energy = task_base.energizer(signals)
    spec = task_base.lossy_specs[0]
    out = lossy_tier_train_forward(
        energy,
        task_base.geometries[spec.name],
        surrogate=task_base.surrogates[spec.name],
        resolver=task_base.resolvers[spec.name],
        run_surrogate=task_base.surrogates[spec.name],
        run_resolver=task_base.resolvers[spec.name],
        run_restorer=task_base.restorers[spec.name],
        run_renderer=task_base.renderer,
    )
    signal_l2(out.recon, signals).backward()
    assert _has_nonzero_grad(task_base.energizer)
    assert _has_nonzero_grad(task_base.restorers)
    assert _has_nonzero_grad(task_base.renderer)
    assert _has_zero_or_no_grad(task_base.surrogates)
    assert _has_zero_or_no_grad(task_base.resolvers)

    # 2. enc_res_ce_weight > 0 changes energizer grads without touching resolver/surrogate/restorer/renderer grads.
    task_base.optimizer.zero_grad(set_to_none=True)
    loss_base, m_base = task_base.compute_batch_loss(signals)
    loss_base.backward()
    assert "loss/enc_res_ce" not in m_base

    loss_enc, m_enc = task_enc.compute_batch_loss(signals)
    loss_enc.backward()
    assert "loss/enc_res_ce" in m_enc
    assert float(m_enc["loss/enc_res_ce_weighted"]) == pytest.approx(0.01 * float(m_enc["loss/enc_res_ce"]), rel=1e-5)
    expected_share = float(m_enc["loss/enc_res_ce_weighted"]) / (
        float(m_enc["loss/rec"]) + float(m_enc["loss/enc_res_ce_weighted"])
    )
    assert float(m_enc["loss/enc_res_ce_share"]) == pytest.approx(expected_share, rel=1e-5)

    enc_diff = sum(
        (p1.grad - p2.grad).abs().sum().item()
        for p1, p2 in zip(task_base.energizer.parameters(), task_enc.energizer.parameters(), strict=True)
        if p1.grad is not None and p2.grad is not None
    )
    assert enc_diff > 0.0

    for mod_base, mod_enc in (
        (task_base.resolvers, task_enc.resolvers),
        (task_base.surrogates, task_enc.surrogates),
        (task_base.restorers, task_enc.restorers),
        (task_base.renderer, task_enc.renderer),
    ):
        for p1, p2 in zip(mod_base.parameters(), mod_enc.parameters(), strict=True):
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)


def test_per_group_grad_clip_isolates_groups() -> None:
    p_rec = torch.nn.Parameter(torch.zeros(4))
    p_res = torch.nn.Parameter(torch.zeros(4))
    p_rec.grad = torch.tensor([0.1, 0.0, 0.0, 0.0])
    p_res.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])

    metrics = clip_param_groups({"rec": [p_rec], "res": [p_res]}, max_norm=0.2)
    assert torch.allclose(p_rec.grad, torch.tensor([0.1, 0.0, 0.0, 0.0]))
    assert torch.allclose(p_res.grad, torch.tensor([0.2, 0.0, 0.0, 0.0]))
    assert float(metrics["grad_norm/rec"]) == pytest.approx(0.1)
    assert float(metrics["grad_norm/res"]) == pytest.approx(10.0)
    assert float(metrics["grad_norm"]) == pytest.approx((0.1**2 + 10.0**2) ** 0.5)


def test_removed_ce_loss_weight_rejected_and_large_enc_res_ce_warns() -> None:
    with pytest.raises(ConfigError, match="ce_loss_weight"):
        load(Phase3bConfig, "phase3b", overrides={"ce_loss_weight": 0.05})
    with pytest.raises(ConfigError, match="ce_loss_weight"):
        load(Phase2Config, "phase2", overrides={"ce_loss_weight": 0.05})
    with pytest.raises(ConfigError, match="enc_res_ce_weight"):
        load(Phase3bConfig, "phase3b", overrides={"enc_res_ce_weight": -0.001})
    with pytest.warns(UserWarning, match="enc_res_ce_weight"):
        load(Phase3bConfig, "phase3b", overrides={"enc_res_ce_weight": 0.05})
