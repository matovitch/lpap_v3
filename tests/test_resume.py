"""Resume round-trip tests for all four trainable stages and both optimizers (adamw, schedulefree)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resmlp import ResMLPConfig
from lpap.resolver import ResolverConfig
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3a import Phase3aConfig, Phase3aTask
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.stages.phase4 import Phase4Config, Phase4Task
from lpap.surrogate import SurrogateConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        image_side=8,
        normalize=False,
        pairs=(
            PairSpec("c8_k4", 8, 4, 11),
            PairSpec("c16_k4", 16, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        rung_widths=(16, 32, 64),
        lifter_blocks=(1, 1, 1),
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp=ResMLPConfig(d_model=64, d_ff=128),
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, position=False),
    )


def _tiny_dataset(device: torch.device) -> ImageSet:
    gen = torch.Generator(device="cpu").manual_seed(9)
    images = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=gen)
    return ImageSet(images, device, normalize=False)


def _run_cfg() -> RunConfig:
    return RunConfig(
        steps=10,
        budget_minutes=5.0,
        log_every=1,
        validate_every=5,
        checkpoint_every=5,
        upload_every=0,
    )


def _assert_weights_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, dict):
            _assert_weights_equal(va, vb)
        elif isinstance(va, torch.Tensor):
            assert torch.equal(va, vb), f"tensor mismatch at {key}: max_abs={(va - vb).abs().max().item()}"
        else:
            assert va == vb


def _build_task(stage: str, optimizer: str, model: ModelConfig, dataset: ImageSet, pca: PCATeacher):
    device = torch.device("cpu")
    run_cfg = _run_cfg()
    torch.manual_seed(42)

    if stage == "phase2":
        cfg = Phase2Config(
            batch_size=8,
            optimizer=optimizer,
            learning_rate=1e-3,
            warmup_steps=2,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            grad_clip=1.0,
            ce_weight_power=2.0,
            surrogate_loss_weight=1.0,
            resolver_loss_weight=1.0,
            validation_batches=1,
            seed=7,
            compile=False,
            gallery_samples=4,
            run=run_cfg,
        )
        return Phase2Task(model, cfg, dataset, pca, device=device, use_triton=False)

    # Seed upstream weights deterministically from a 1-step Phase 2 task.
    p2_cfg = Phase2Config(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=1.0,
        resolver_loss_weight=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=run_cfg,
    )
    p2_task = Phase2Task(model, p2_cfg, dataset, pca, device=device, use_triton=False)
    p2_task.train_step()
    p2_weights = p2_task.weights()

    if stage == "phase3a":
        cfg3a = Phase3aConfig(
            batch_size=8,
            optimizer=optimizer,
            learning_rate=1e-3,
            warmup_steps=2,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            grad_clip=1.0,
            ce_weight_power=2.0,
            validation_batches=1,
            seed=7,
            compile=False,
            run=run_cfg,
        )
        return Phase3aTask(model, cfg3a, dataset, p2_weights, device=device, use_triton=False)

    p3a_cfg = Phase3aConfig(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_weight_power=2.0,
        validation_batches=1,
        seed=7,
        compile=False,
        run=run_cfg,
    )
    p3a_task = Phase3aTask(model, p3a_cfg, dataset, p2_weights, device=device, use_triton=False)
    p3a_task.train_step()
    p3a_weights = p3a_task.weights()

    if stage == "phase3b":
        cfg3b = Phase3bConfig(
            batch_size=8,
            optimizer=optimizer,
            learning_rate=1e-3,
            warmup_steps=2,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            grad_clip=1.0,
            ce_weight_power=2.0,
            surrogate_loss_weight=1.0,
            resolver_loss_weight=1.0,
            validation_batches=1,
            seed=7,
            compile=False,
            gallery_samples=4,
            run=run_cfg,
        )
        return Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase2_weights=p2_weights,
            phase3a_weights=p3a_weights,
            device=device,
            use_triton=False,
        )

    assert stage == "phase4"
    p3b_cfg = Phase3bConfig(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=1.0,
        resolver_loss_weight=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=run_cfg,
    )
    p3b_task = Phase3bTask(
        model,
        p3b_cfg,
        dataset,
        phase2_weights=p2_weights,
        phase3a_weights=p3a_weights,
        device=device,
        use_triton=False,
    )
    p3b_task.train_step()
    p3b_weights = p3b_task.weights()

    cfg4 = Phase4Config(
        batch_size=8,
        optimizer=optimizer,
        learning_rate=1e-3,
        warmup_steps=2,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        ce_weight_power=2.0,
        resolver_loss_weight=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=run_cfg,
    )
    return Phase4Task(model, cfg4, dataset, p3b_weights, device=device, use_triton=False)


@pytest.mark.parametrize("optimizer", ["adamw", "schedulefree"])
@pytest.mark.parametrize("stage", ["phase2", "phase3a", "phase3b", "phase4"])
def test_resume_round_trip_exact(tmp_path: Path, stage: str, optimizer: str):
    model = _tiny_model()
    dataset = _tiny_dataset(torch.device("cpu"))
    pca = PCATeacher.fit(dataset.iter_train(16), model.rung_widths)

    task = _build_task(stage, optimizer, model, dataset, pca)
    for _ in range(4):
        task.train_step()

    ckpt_path = tmp_path / f"{stage}_{optimizer}_last.pt"
    checkpoint.save(task.state_dict(), ckpt_path)
    eval_weights_before = task.weights()

    # Continue original task for 3 steps.
    expected_losses = []
    for _ in range(3):
        m = task.train_step()
        loss_key = "loss/energy_mse" if stage == "phase3a" else "loss/total"
        expected_losses.append(float(m[loss_key]))
    expected_final = task.weights()

    # Resume from disk into a brand-new task instance and verify bit-exact match.
    resumed = _build_task(stage, optimizer, model, dataset, pca)
    resumed.load_state_dict(checkpoint.load(ckpt_path))
    _assert_weights_equal(resumed.weights(), eval_weights_before)

    resumed_losses = []
    for _ in range(3):
        m = resumed.train_step()
        loss_key = "loss/energy_mse" if stage == "phase3a" else "loss/total"
        resumed_losses.append(float(m[loss_key]))

    assert resumed_losses == pytest.approx(expected_losses, rel=0.0, abs=1e-6)
    _assert_weights_equal(resumed.weights(), expected_final)
