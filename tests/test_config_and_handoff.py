"""Config invariants, checkpoint↔ModelConfig consistency, and Phase 3b from_scratch guard tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, StorageConfig, load, to_dict
from lpap.runtime.run import RunConfig
from lpap.stages import phase1, phase2, phase3b
from lpap.stages.phase3a import Phase3aConfig, Phase3aTask
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SurrogateConfig


def _base_model(*, d_ff: int = 128) -> ModelConfig:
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
        resmlp_d_ff=d_ff,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def test_model_config_rejects_bad_pair_order_and_rung_widths():
    common = dict(
        value_count=64,
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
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

    # Non-increasing lossy bucket_counts.
    with pytest.raises(ConfigError, match="bucket_count"):
        ModelConfig(
            **common,
            pairs=(PairSpec("c16_k4", 16, 4, 22), PairSpec("c8_k4", 8, 4, 11), PairSpec("lossless", 64, 1)),
            rung_widths=(16, 32, 64),
            lifter_blocks=(1, 1, 1),
            restorer_blocks=(1, 1),
        )


def test_notify_missing_tocsin_is_silent_noop(monkeypatch: pytest.MonkeyPatch):
    import sys

    from lpap.runtime import notify

    monkeypatch.setitem(sys.modules, "tocsin", None)
    assert notify.enabled() is False
    assert notify.send("title", "body") is False


def test_phase3b_from_scratch_guard(tmp_path: Path):
    model = _base_model()
    raw = torch.randint(0, 256, (32, 1, 8, 8), dtype=torch.uint8)
    dataset = ImageSet(raw, torch.device("cpu"))
    cfg3b = Phase3bConfig(
        batch_size=4,
        learning_rate=1e-3,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=1.0,
        ce_loss_weight=1.0,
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
        Phase3bTask(model, cfg3b, dataset, device=torch.device("cpu"))

    with pytest.raises(ValueError, match="from_scratch"):
        phase3b.train(tmp_path, run="bad", upload=False, device=torch.device("cpu"))

    # Explicit from_scratch=True succeeds.
    task = Phase3bTask(model, cfg3b, dataset, from_scratch=True, device=torch.device("cpu"))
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
        )

    # Mixing phase3b_weights with phase2_weights/phase3a_weights or from_scratch is rejected.
    p3b_weights = task.weights()
    with pytest.raises(ValueError, match="exactly one"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase3b_weights=p3b_weights,
            from_scratch=True,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="exactly one"):
        Phase3bTask(
            model,
            cfg3b,
            dataset,
            phase2_weights=p3b_weights,
            phase3a_weights=p3b_weights,
            phase3b_weights=p3b_weights,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="exactly one"):
        phase3b.train(
            tmp_path,
            run="bad-mix",
            phase2_source="p2",
            phase3a_source="p3a",
            phase3b_source="p3b",
            upload=False,
            device=torch.device("cpu"),
        )


def test_phase3b_continuation_loads_all_weights_and_checks_model(tmp_path: Path):
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    images_path = tmp_path / "images.pt"
    torch.save({"images": raw}, images_path)

    # Run a 2-step from-scratch Phase 3b run to produce a real best.pt checkpoint.
    common_overrides = {
        "batch_size": 8,
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "validation_batches": 1,
        "compile": False,
        "gallery_samples": 2,
        "run": {
            "steps": 2,
            "budget_minutes": 5.0,
            "log_every": 1,
            "validate_every": 2,
            "checkpoint_every": 2,
            "upload_every": 2,
        },
    }
    phase3b.train(
        tmp_path,
        run="p3b-s1",
        from_scratch=True,
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    saved = torch.load(tmp_path / "runs" / "p3b-s1" / "best.pt", map_location="cpu", weights_only=False)["weights"]

    # Continuation via Phase3bTask copies all five module families and starts at step 0.
    cfg3b = load(Phase3bConfig, "phase3b", common_overrides)
    cont = Phase3bTask(model_a, cfg3b, ImageSet(raw, device), phase3b_weights=saved, device=device)
    assert cont.step_count == 0
    for key in ("energizer", "surrogates", "resolvers", "restorers", "renderer"):
        for name, tensor in saved[key].items():
            assert torch.equal(cont.weights()[key][name], tensor), f"mismatch in {key}.{name}"

    # Mismatched ModelConfig is rejected.
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3bTask(model_b, cfg3b, ImageSet(raw, device), phase3b_weights=saved, device=device)

    # End-to-end phase3b.train continuation from run name succeeds.
    res = phase3b.train(
        tmp_path,
        run="p3b-s2",
        phase3b_source="p3b-s1",
        overrides=common_overrides,
        model_overrides=to_dict(model_a),
        upload=False,
        images_path=images_path,
        device=device,
    )
    assert res.step == 2
    assert res.reason == "target"


def test_checkpoint_model_config_mismatch_raises(tmp_path: Path):
    device = torch.device("cpu")
    model_a = _base_model(d_ff=128)
    model_b = _base_model(d_ff=192)
    raw = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    dataset = ImageSet(raw, device)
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

    # Direct task-level checks for Phase 3a and Phase 3b.
    pca = PCATeacher.fit(dataset.iter_train(16), model_a.rung_widths)
    p2_task = phase2.Phase2Task(
        model_a,
        phase2.Phase2Config(
            batch_size=8,
            learning_rate=1e-3,
            warmup_steps=1,
            min_lr_ratio=0.1,
            weight_decay=0.0,
            grad_clip=1.0,
            ce_loss_weight=1.0,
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
    )
    p2_weights = p2_task.weights()

    cfg3a = load(Phase3aConfig, "phase3a", {"batch_size": 8, "compile": False})
    with pytest.raises(ConfigError, match="mismatch"):
        Phase3aTask(model_b, cfg3a, dataset, p2_weights, device=device)

    p3a_task = Phase3aTask(model_a, cfg3a, dataset, p2_weights, device=device)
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
        )
