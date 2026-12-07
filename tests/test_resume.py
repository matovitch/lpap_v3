"""Resume round-trip tests for all three trainable stages."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resolver import ResolverConfig
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3a import Phase3aConfig, Phase3aTask
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SurrogateConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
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
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def _tiny_dataset(device: torch.device) -> ImageSet:
    gen = torch.Generator(device="cpu").manual_seed(9)
    images = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=gen)
    return ImageSet(images, device)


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


def _build_task(stage: str, model: ModelConfig, dataset: ImageSet, pca: PCATeacher):
    device = torch.device("cpu")
    run_cfg = _run_cfg()
    torch.manual_seed(42)

    if stage == "phase2":
        cfg = Phase2Config(
            batch_size=8,
            learning_rate=1e-3,
            warmup_steps=2,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            grad_clip=1.0,
            ce_loss_weight=1.0,
            validation_batches=1,
            seed=7,
            compile=False,
            gallery_samples=4,
            run=run_cfg,
        )
        return Phase2Task(model, cfg, dataset, pca, device=device)

    # Seed upstream weights deterministically from a 1-step Phase 2 task.
    p2_cfg = Phase2Config(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_loss_weight=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=run_cfg,
    )
    p2_task = Phase2Task(model, p2_cfg, dataset, pca, device=device)
    p2_task.train_step()
    p2_weights = p2_task.weights()

    if stage == "phase3a":
        cfg3a = Phase3aConfig(
            batch_size=8,
            learning_rate=1e-3,
            warmup_steps=2,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            grad_clip=1.0,
            validation_batches=1,
            seed=7,
            compile=False,
            run=run_cfg,
        )
        return Phase3aTask(model, cfg3a, dataset, p2_weights, device=device)

    p3a_cfg = Phase3aConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        run=run_cfg,
    )
    p3a_task = Phase3aTask(model, p3a_cfg, dataset, p2_weights, device=device)
    p3a_task.train_step()
    p3a_weights = p3a_task.weights()

    assert stage == "phase3b"
    cfg3b = Phase3bConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=2,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        ce_loss_weight=1.0,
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
    )


@pytest.mark.parametrize("stage", ["phase2", "phase3a", "phase3b"])
def test_resume_round_trip_exact(tmp_path: Path, stage: str):
    model = _tiny_model()
    dataset = _tiny_dataset(torch.device("cpu"))
    pca = PCATeacher.fit(dataset.iter_train(16), model.rung_widths)

    task = _build_task(stage, model, dataset, pca)
    for _ in range(4):
        task.train_step()

    ckpt_path = tmp_path / f"{stage}_last.pt"
    checkpoint.save(task.state_dict(), ckpt_path)
    weights_before = task.weights()

    # Continue original task for 3 steps.
    expected_losses = []
    for _ in range(3):
        m = task.train_step()
        loss_key = "loss/energy_mse" if stage == "phase3a" else "loss/total"
        expected_losses.append(float(m[loss_key]))
    expected_final = task.weights()

    # Resume from disk into a brand-new task instance and verify bit-exact match.
    resumed = _build_task(stage, model, dataset, pca)
    resumed.load_state_dict(checkpoint.load(ckpt_path))
    _assert_weights_equal(resumed.weights(), weights_before)

    resumed_losses = []
    for _ in range(3):
        m = resumed.train_step()
        loss_key = "loss/energy_mse" if stage == "phase3a" else "loss/total"
        resumed_losses.append(float(m[loss_key]))

    assert resumed_losses == pytest.approx(expected_losses, rel=0.0, abs=1e-6)
    _assert_weights_equal(resumed.weights(), expected_final)


def test_phase3b_resume_round_trip_with_ema(tmp_path: Path):
    model = _tiny_model()
    device = torch.device("cpu")
    dataset = _tiny_dataset(device)
    cfg = Phase3bConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=2,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        ce_loss_weight=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=_run_cfg(),
        schedule="constant",
        ema_decay=0.8,
    )
    torch.manual_seed(42)
    task = Phase3bTask(model, cfg, dataset, from_scratch=True, device=device)
    for _ in range(4):
        task.train_step()

    ckpt_path = tmp_path / "phase3b_ema_last.pt"
    checkpoint.save(task.state_dict(), ckpt_path)
    ema_before = task.weights()
    raw_before = task.state_dict()["weights"]

    expected_losses = [float(task.train_step()["loss/total"]) for _ in range(3)]
    expected_ema_final = task.weights()
    expected_raw_final = task.state_dict()["weights"]

    torch.manual_seed(99)
    resumed = Phase3bTask(model, cfg, dataset, from_scratch=True, device=device)
    resumed.load_state_dict(checkpoint.load(ckpt_path))
    _assert_weights_equal(resumed.weights(), ema_before)
    _assert_weights_equal(resumed.state_dict()["weights"], raw_before)

    resumed_losses = [float(resumed.train_step()["loss/total"]) for _ in range(3)]
    assert resumed_losses == pytest.approx(expected_losses, rel=0.0, abs=1e-6)
    _assert_weights_equal(resumed.weights(), expected_ema_final)
    _assert_weights_equal(resumed.state_dict()["weights"], expected_raw_final)
