"""Config invariants, checkpoint↔ModelConfig consistency, and Phase 3b from_scratch guard tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resmlp import ResMLPConfig
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, StorageConfig, load, to_dict
from lpap.runtime.run import RunConfig
from lpap.stages import phase1, phase2, phase3b
from lpap.stages.phase3a import Phase3aConfig, Phase3aTask
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.stages.phase4 import Phase4Config, Phase4Task
from lpap.surrogate import SurrogateConfig


def _base_model(*, d_ff: int = 128) -> ModelConfig:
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
        resmlp=ResMLPConfig(d_model=64, d_ff=d_ff),
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, position=False),
    )


def test_model_config_rejects_bad_pair_order_and_rung_widths():
    common = dict(
        value_count=64,
        image_side=8,
        normalize=False,
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp=ResMLPConfig(d_model=64, d_ff=128),
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, position=False),
    )

    # Last pair is not lossless.
    with pytest.raises(ConfigError, match="lossless"):
        ModelConfig(
            **common,
            pairs=(PairSpec("lossless", 64, 1), PairSpec("c8_k4", 8, 4, 11)),
            rung_widths=(16, 64),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Non-final pair is lossless.
    with pytest.raises(ConfigError, match="lossy"):
        ModelConfig(
            **common,
            pairs=(PairSpec("ll1", 64, 1), PairSpec("ll2", 64, 1)),
            rung_widths=(16, 64),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Final rung width != value_count.
    with pytest.raises(ConfigError, match="rung_widths"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 48),
            lifter_blocks=(1, 1),
            restorer_blocks=(1,),
        )

    # Non-increasing rung widths.
    with pytest.raises(ConfigError, match="strictly increasing"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c8_k4", 8, 4, 11), PairSpec("c16_k4", 16, 4, 22), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 16, 64),
            lifter_blocks=(1, 1, 1),
            restorer_blocks=(1, 1),
        )


def test_phase3a_config_ce_weight_power():
    default_cfg = load(Phase3aConfig, "phase3a")
    assert default_cfg.ce_weight_power == 2.0
    override_cfg = load(Phase3aConfig, "phase3a", {"ce_weight_power": 1.0})
    assert override_cfg.ce_weight_power == 1.0


def test_phase3b_from_scratch_guard(tmp_path: Path):
    model = _base_model()
    raw = torch.randint(0, 256, (32, 1, 8, 8), dtype=torch.uint8)
    dataset = ImageSet(raw, torch.device("cpu"), normalize=False)
    cfg3b = Phase3bConfig(
        batch_size=4,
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
        seed=0,
        compile=False,
        gallery_samples=2,
        run=RunConfig(
            steps=2,
            budget_minutes=5.0,
            log_every=1,
            validate_every=2,
            checkpoint_every=2,
            upload_every=0,
        ),
    )

    with pytest.raises(ValueError, match="from_scratch"):
        Phase3bTask(model, cfg3b, dataset, device=torch.device("cpu"), use_triton=False)

    with pytest.raises(ValueError, match="from_scratch"):
        phase3b.train(tmp_path, run="bad", upload=False, device=torch.device("cpu"))

    # Explicit from_scratch=True succeeds.
    task = Phase3bTask(model, cfg3b, dataset, from_scratch=True, device=torch.device("cpu"), use_triton=False)
    assert task.step_count == 0

    # Mixing from_scratch=True with checkpoint weights is rejected.
    with pytest.raises(ValueError, match="from_scratch"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase2_weights={"model": to_dict(model)},
            from_scratch=True,
            device=torch.device("cpu"),
            use_triton=False,
        )


def test_checkpoint_model_config_mismatch_raises(tmp_path: Path):
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    dataset = ImageSet(raw, device, normalize=False)
    storage = StorageConfig(artifacts_repo="unused", images_bucket="unused", images_remote="unused")

    # Save PCA under model_a, attempt to load in Phase 2 under model_b.
    p1 = phase1.fit_on_dataset(
        dataset, root=tmp_path, run="p1", model=model_a, storage=storage, upload=False, device=device
    )
    with pytest.raises(ConfigError, match="mismatch"):
        phase2.train(
            tmp_path,
            run="p2-bad",
            pca_source=p1.path,
            model_overrides=to_dict(model_b),
            overrides={"batch_size": 8, "compile": False},
            upload=False,
            images_path=tmp_path / "unused.pt",
            device=device,
        )

    # Direct task-level checks for Phase 3a, Phase 3b, Phase 4.
    pca = PCATeacher.fit(dataset.iter_train(16), model_a.rung_widths)
    p2_task = phase2.Phase2Task(
        model_a,
        phase2.Phase2Config(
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
            seed=0,
            compile=False,
            gallery_samples=2,
            run=RunConfig(
                steps=1,
                budget_minutes=5.0,
                log_every=1,
                validate_every=1,
                checkpoint_every=1,
                upload_every=0,
            ),
        ),
        dataset,
        pca,
        device=device,
        use_triton=False,
    )
    p2_weights = p2_task.weights()

    cfg3a = load(Phase3aConfig, "phase3a", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3aTask(model_b, cfg3a, dataset, p2_weights, device=device, use_triton=False)

    p3a_task = Phase3aTask(model_a, cfg3a, dataset, p2_weights, device=device, use_triton=False)
    p3a_weights = p3a_task.weights()

    cfg3b = load(Phase3bConfig, "phase3b", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3bTask(
            model_b,
            cfg3b,
            dataset,
            phase2_weights=p2_weights,
            phase3a_weights=p3a_weights,
            device=device,
            use_triton=False,
        )

    p3b_task = Phase3bTask(
        model_a,
        cfg3b,
        dataset,
        phase2_weights=p2_weights,
        phase3a_weights=p3a_weights,
        device=device,
        use_triton=False,
    )
    cfg4 = load(Phase4Config, "phase4", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase4Task(model_b, cfg4, dataset, p3b_task.weights(), device=device, use_triton=False)
