"""Stage A tests for end-to-end gradient routing across Phases 2, 3b, and 4."""

from __future__ import annotations

import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resmlp import ResMLPConfig
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.stages.phase4 import Phase4Config, Phase4Task
from lpap.surrogate import SurrogateConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        image_side=8,
        normalize=False,
        rung_widths=(16, 32, 48, 64),
        lifter_blocks=(2, 1, 1, 1),
        restorer_blocks=(1, 1, 1),
        renderer_blocks=1,
        energizer_blocks=2,
        resmlp=ResMLPConfig(d_model=64, d_ff=128),
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, position=False),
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
    return ImageSet(raw, "cpu", normalize=False)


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

    # With CE weights = 0, L_rec must NOT leak any gradient into surrogates or resolvers.
    cfg_no_ce = Phase2Config(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=0.0,
        resolver_loss_weight=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task = Phase2Task(model, cfg_no_ce, dataset, pca, device=torch.device("cpu"), use_triton=False)
    loss, _ = task.compute_batch_loss(signals)
    loss.backward()

    assert _has_nonzero_grad(task.lifters)
    assert _has_nonzero_grad(task.restorers)
    assert _has_nonzero_grad(task.renderer)
    assert _has_zero_or_no_grad(task.surrogates)
    assert _has_zero_or_no_grad(task.resolvers)

    # With CE weights > 0, all 5 module families receive nonzero finite gradients.
    cfg_full = Phase2Config(**{**cfg_no_ce.__dict__, "surrogate_loss_weight": 0.05, "resolver_loss_weight": 0.05})
    task_full = Phase2Task(model, cfg_full, dataset, pca, device=torch.device("cpu"), use_triton=False)
    loss_full, _ = task_full.compute_batch_loss(signals)
    loss_full.backward()

    for mod in (task_full.lifters, task_full.surrogates, task_full.resolvers, task_full.restorers, task_full.renderer):
        assert _has_nonzero_grad(mod)
        assert all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None)


def test_phase3b_and_phase4_gradient_routing() -> None:
    torch.manual_seed(1)
    model = _tiny_model()
    dataset = _tiny_dataset()
    signals = dataset.sample_train(8, torch.Generator().manual_seed(2))

    cfg3b_no_ce = Phase3bConfig(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=0.0,
        resolver_loss_weight=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task3b = Phase3bTask(model, cfg3b_no_ce, dataset, from_scratch=True, device=torch.device("cpu"), use_triton=False)
    loss3b, _ = task3b.compute_batch_loss(signals)
    loss3b.backward()

    assert _has_nonzero_grad(task3b.energizer)
    assert _has_nonzero_grad(task3b.restorers)
    assert _has_nonzero_grad(task3b.renderer)
    assert _has_zero_or_no_grad(task3b.surrogates)
    assert _has_zero_or_no_grad(task3b.resolvers)

    # Phase 4: energizer is frozen; resolvers train ONLY from CE; restorers+renderer from L_rec.
    p3b_weights = task3b.weights()
    cfg4_no_ce = Phase4Config(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        ce_weight_power=2.0,
        resolver_loss_weight=0.0,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=_tiny_run(),
    )
    task4 = Phase4Task(model, cfg4_no_ce, dataset, p3b_weights, device=torch.device("cpu"), use_triton=False)
    loss4, _ = task4.compute_batch_loss(signals)
    loss4.backward()
    assert _has_zero_or_no_grad(task4.energizer)
    assert _has_zero_or_no_grad(task4.resolvers)
    assert _has_nonzero_grad(task4.restorers)
    assert _has_nonzero_grad(task4.renderer)

    cfg4_full = Phase4Config(**{**cfg4_no_ce.__dict__, "resolver_loss_weight": 0.05})
    task4_full = Phase4Task(model, cfg4_full, dataset, p3b_weights, device=torch.device("cpu"), use_triton=False)
    loss4_full, _ = task4_full.compute_batch_loss(signals)
    loss4_full.backward()
    assert _has_zero_or_no_grad(task4_full.energizer)
    assert _has_nonzero_grad(task4_full.resolvers)
    assert _has_nonzero_grad(task4_full.restorers)
    assert _has_nonzero_grad(task4_full.renderer)
