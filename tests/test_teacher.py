"""Tests for unified image-residual teachers (LPAPTeacher + looped-back Phase 3b -> Phase 2 -> Phase 3a)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.inspector import load_run_checkpoint
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ConfigError, ModelConfig, to_dict
from lpap.runtime.hub import ArtifactStore
from lpap.stages import phase2, phase3a, phase3b
from lpap.surrogate import SurrogateConfig
from lpap.teacher import LPAPTeacher, teacher_from_payload


def _model_with_pairs(pairs: tuple[PairSpec, ...], rung_widths: tuple[int, ...]) -> ModelConfig:
    n_rungs = len(pairs)
    return ModelConfig(
        value_count=64,
        rung_widths=rung_widths,
        lifter_blocks=(1,) * n_rungs,
        restorer_blocks=(1,) * (n_rungs - 1),
        renderer_blocks=1,
        energizer_blocks=1,
        resmlp_d_ff=64,
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
        pairs=pairs,
    )


def _make_archive(path: Path) -> tuple[Path, ImageSet]:
    gen = torch.Generator().manual_seed(17)
    imgs = torch.randint(0, 256, (48, 1, 8, 8), generator=gen, dtype=torch.uint8)
    torch.save({"images": imgs}, path)
    return path, ImageSet(imgs, "cpu")


def test_lpap_teacher_unit_rms_telescoping_and_payload_roundtrip(tmp_path: Path) -> None:
    images_path, ds = _make_archive(tmp_path / "imgs.pt")
    teacher_model = _model_with_pairs(
        (
            PairSpec("c4_k4", 4, 4, 11),
            PairSpec("c8_k4", 8, 4, 22),
            PairSpec("c16_k4", 16, 4, 33),
            PairSpec("lossless", 64, 1),
        ),
        (8, 16, 32, 64),
    )
    phase3b.train(
        tmp_path,
        run="p3b-teacher",
        from_scratch=True,
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 1,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 2,
            "run.steps": 2,
            "run.log_every": 1,
            "run.validate_every": 2,
            "run.checkpoint_every": 2,
            "run.upload_every": 2,
        },
        model_overrides=to_dict(teacher_model),
        upload=False,
        images_path=images_path,
        device=torch.device("cpu"),
    )
    saved = torch.load(tmp_path / "runs" / "p3b-teacher" / "best.pt", map_location="cpu", weights_only=False)["weights"]

    # Default selection with rung_count=3 picks the 2 coarsest lossy tiers (c4_k4, c8_k4),
    # matching the halved-C loop where Phase 3 carries one extra coarse tier beyond Phase 2.
    teacher = LPAPTeacher.from_phase3b(saved, ds.iter_train(16), rung_count=3, device="cpu")
    assert teacher.tier_names == ("c4_k4", "c8_k4")
    assert teacher.rung_count == 3
    assert set(teacher.resolvers.keys()) == {"c4_k4", "c8_k4"}

    train_x = ds.batch(ds.train)
    residuals, targets = teacher.residuals_and_targets(train_x)
    assert len(residuals) == 3 and len(targets) == 3
    assert torch.equal(residuals[0], targets[0])
    assert torch.equal(targets[-1], train_x)

    # Every delta residual has unit scalar RMS over train and telescopes back to x.
    rebuilt = residuals[0].clone()
    for idx, res in enumerate(residuals[1:]):
        rms = res.square().mean().sqrt()
        assert torch.isclose(rms, torch.tensor(1.0), atol=1e-4), f"expected unit RMS, got {rms.item()}"
        rebuilt = rebuilt + res * teacher.delta_rms[idx]
    assert torch.allclose(rebuilt, train_x, atol=1e-5)

    # Payload round-trip via teacher_from_payload matches bit-for-bit.
    restored = teacher_from_payload(teacher.to_payload(), device="cpu")
    assert isinstance(restored, LPAPTeacher)
    res2, tgt2 = restored.residuals_and_targets(train_x[:8])
    for a, b in zip(residuals, res2, strict=True):
        assert torch.allclose(a[:8], b, atol=1e-6)
    for a, b in zip(targets, tgt2, strict=True):
        assert torch.allclose(a[:8], b, atol=1e-6)

    # Explicit tier validation catches bad order and count mismatch.
    with pytest.raises(ConfigError, match="strictly increasing"):
        LPAPTeacher.from_phase3b(saved, ds.iter_train(16), tier_names=("c8_k4", "c4_k4"), rung_count=3)
    with pytest.raises(ConfigError, match="student lossy tier count"):
        LPAPTeacher.from_phase3b(saved, ds.iter_train(16), tier_names=("c4_k4",), rung_count=3)


def test_looped_phase3b_to_phase2_to_phase3a_and_inspector(tmp_path: Path) -> None:
    images_path, ds = _make_archive(tmp_path / "imgs.pt")
    cpu = torch.device("cpu")

    # 3-lossy-tier Phase 3b teacher -> 2-lossy-tier Phase 2 / 3a student (halved-C loop).
    teacher_model = _model_with_pairs(
        (
            PairSpec("c4_k4", 4, 4, 11),
            PairSpec("c8_k4", 8, 4, 22),
            PairSpec("c16_k4", 16, 4, 33),
            PairSpec("lossless", 64, 1),
        ),
        (8, 16, 32, 64),
    )
    student_model = _model_with_pairs(
        (
            PairSpec("c8_k4", 8, 4, 22),
            PairSpec("c16_k4", 16, 4, 33),
            PairSpec("lossless", 64, 1),
        ),
        (16, 32, 64),
    )

    phase3b.train(
        tmp_path,
        run="p3b-gen0",
        from_scratch=True,
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 1,
            "ema_decay": 0.5,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 2,
            "run.steps": 2,
            "run.log_every": 1,
            "run.validate_every": 2,
            "run.checkpoint_every": 2,
            "run.upload_every": 2,
        },
        model_overrides=to_dict(teacher_model),
        upload=False,
        images_path=images_path,
        device=cpu,
    )

    # Phase 2 trains directly from Phase 3b last.pt (verifying EMA extraction + auto tier selection).
    p2 = phase2.train(
        tmp_path,
        run="p2-gen1",
        teacher_source="p3b-gen0",
        teacher_file="last.pt",
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 1,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 2,
            "run.steps": 4,
            "run.log_every": 2,
            "run.validate_every": 2,
            "run.checkpoint_every": 4,
            "run.upload_every": 4,
        },
        model_overrides=to_dict(student_model),
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p2.step == 4

    # Phase 3a reloads the embedded LPAPTeacher without needing a separate teacher_source.
    p3a = phase3a.train(
        tmp_path,
        run="p3a-gen1",
        phase2_source="p2-gen1",
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 1,
            "validation_batches": 1,
            "compile": False,
            "run.steps": 4,
            "run.log_every": 2,
            "run.validate_every": 2,
            "run.checkpoint_every": 4,
            "run.upload_every": 4,
        },
        model_overrides=to_dict(student_model),
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p3a.step == 4

    # Inspector loads and energizes the Phase 2 run backed by LPAPTeacher.
    store = ArtifactStore(tmp_path, repo_id=None)
    loaded = load_run_checkpoint(store, "p2-gen1", device=cpu)
    assert loaded.has_codec
    assert isinstance(loaded.teacher, LPAPTeacher)
    assert loaded.pca is None
    val_batch = ds.batch(ds.validation)
    energy = loaded.energize(val_batch)
    assert energy.shape == val_batch.shape
