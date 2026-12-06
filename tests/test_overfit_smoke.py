"""Stage B end-to-end smoke test: Phase 1 → Phase 2 → Phase 3a → Phase 3b → Phase 4 on tiny images."""

from __future__ import annotations

from pathlib import Path

import torch

from lpap.stages import phase1, phase2, phase3a, phase3b, phase4


def _tiny_model_overrides() -> dict[str, object]:
    return {
        "value_count": 64,
        "image_side": 8,
        "normalize": False,
        "rung_widths": [16, 32, 48, 64],
        "lifter_blocks": [2, 1, 1, 1],
        "restorer_blocks": [1, 1, 1],
        "renderer_blocks": 1,
        "energizer_blocks": 2,
        "resmlp.d_model": 64,
        "resmlp.d_ff": 128,
        "surrogate.hidden_dim": 16,
        "surrogate.layer_count": 1,
        "surrogate.head_count": 2,
        "resolver.hidden_dim": 16,
        "resolver.layer_count": 1,
        "resolver.head_count": 2,
        "pairs": [
            {"name": "c8_k4", "bucket_count": 8, "k_max": 4, "permutation_seed": 11},
            {"name": "c16_k4", "bucket_count": 16, "k_max": 4, "permutation_seed": 22},
            {"name": "c32_k4", "bucket_count": 32, "k_max": 4, "permutation_seed": 33},
            {"name": "lossless", "bucket_count": 64, "k_max": 1},
        ],
    }


def _make_synthetic_archive(path: Path) -> Path:
    # Low-rank smooth 8x8 images so a tiny 1-batch overfit converges sharply in a few steps.
    gen = torch.Generator().manual_seed(42)
    ys = torch.linspace(-1.0, 1.0, 8).view(1, 1, 8, 1)
    xs = torch.linspace(-1.0, 1.0, 8).view(1, 1, 1, 8)
    count = 32
    a = torch.randn(count, 1, 1, 1, generator=gen) * 0.4
    b = torch.randn(count, 1, 1, 1, generator=gen) * 0.4
    c = torch.randn(count, 1, 1, 1, generator=gen) * 0.3
    imgs = (0.5 + a * xs + b * ys + c * xs * ys).clamp(0.0, 1.0)
    u8 = (imgs * 255.0).round().to(torch.uint8)
    torch.save({"images": u8}, path)
    return path


def test_full_v3_pipeline_phase1_through_phase4(tmp_path: Path) -> None:
    images_path = _make_synthetic_archive(tmp_path / "tiny_images.pt")
    root = tmp_path / "root"
    model_ov = _tiny_model_overrides()
    cpu = torch.device("cpu")

    # Phase 1: exact PCA teacher.
    p1 = phase1.fit(
        root,
        run="p1",
        batch_size=16,
        upload=False,
        images_path=images_path,
        model_overrides=model_ov,
        device=cpu,
    )
    assert p1.path.is_file()
    assert p1.metrics["pca_mse/c8_k4"] > p1.metrics["pca_mse/c16_k4"] > p1.metrics["pca_mse/c32_k4"]
    assert p1.metrics["pca_mse/lossless"] == 0.0

    # Phase 2: additive lifter stack + LPAP.
    p2 = phase2.train(
        root,
        run="p2",
        pca_source="p1",
        overrides={
            "batch_size": 8,
            "learning_rate": 3e-3,
            "warmup_steps": 2,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 4,
            "run.steps": 20,
            "run.log_every": 10,
            "run.validate_every": 10,
            "run.checkpoint_every": 20,
            "run.upload_every": 20,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p2.step == 20
    assert (root / "runs" / "p2" / "best.pt").is_file()
    assert (root / "runs" / "p2" / "gallery.png").is_file()
    assert "energy_std/lossless" in p2.last_validation

    # Phase 3a: energizer distillation against frozen Phase 2 e_ll.
    p3a = phase3a.train(
        root,
        run="p3a",
        phase2_source="p2",
        overrides={
            "batch_size": 8,
            "learning_rate": 3e-3,
            "warmup_steps": 2,
            "validation_batches": 1,
            "compile": False,
            "run.steps": 20,
            "run.log_every": 10,
            "run.validate_every": 10,
            "run.checkpoint_every": 20,
            "run.upload_every": 20,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p3a.step == 20
    assert (root / "runs" / "p3a" / "best.pt").is_file()
    assert "rec_vs_x/mean" in p3a.last_validation

    # Phase 3b: raw end-to-end fine-tune.
    p3b = phase3b.train(
        root,
        run="p3b",
        phase2_source="p2",
        phase3a_source="p3a",
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 2,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 4,
            "run.steps": 10,
            "run.log_every": 5,
            "run.validate_every": 5,
            "run.checkpoint_every": 10,
            "run.upload_every": 10,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p3b.step == 10
    assert (root / "runs" / "p3b" / "best.pt").is_file()
    assert (root / "runs" / "p3b" / "gallery.png").is_file()

    # Phase 4: optional exact-LPAP backend polish.
    p4 = phase4.train(
        root,
        run="p4",
        phase3b_source="p3b",
        overrides={
            "batch_size": 8,
            "learning_rate": 1e-3,
            "warmup_steps": 2,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 4,
            "run.steps": 10,
            "run.log_every": 5,
            "run.validate_every": 5,
            "run.checkpoint_every": 10,
            "run.upload_every": 10,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert p4.step == 10
    assert (root / "runs" / "p4" / "best.pt").is_file()
    assert (root / "runs" / "p4" / "gallery.png").is_file()
