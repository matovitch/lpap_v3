"""End-to-end smoke test: scratch training + cooldown continuation on tiny synthetic images."""

from __future__ import annotations

from pathlib import Path

import torch

from lpap.train import train


def _tiny_model_overrides() -> dict[str, object]:
    return {
        "value_count": 64,
        "input_offset": 0.5,
        "transform_blocks": 2,
        "restorer_blocks": [1, 1, 1],
        "resmlp_d_ff": 128,
        "resolver.hidden_dim": 16,
        "resolver.layer_count": 1,
        "resolver.head_count": 2,
        "resolver.mp_before": 1,
        "resolver.mp_after": 1,
        "resolver.mp_hidden_dim": 8,
        "resolver.sinkhorn_iters": 4,
        "resolver.sinkhorn_mid_iters": 2,
        "pairs": [
            {"name": "c8_k4", "bucket_count": 8, "k_max": 4, "permutation_seed": 11},
            {"name": "c16_k4", "bucket_count": 16, "k_max": 4, "permutation_seed": 22},
            {"name": "c32_k4", "bucket_count": 32, "k_max": 4, "permutation_seed": 33},
            {"name": "lossless", "bucket_count": 64, "k_max": 1},
        ],
    }


def _make_synthetic_archive(path: Path) -> Path:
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


def test_end_to_end_scratch_and_cooldown_smoke(tmp_path: Path) -> None:
    images_path = _make_synthetic_archive(tmp_path / "tiny_images.pt")
    root = tmp_path / "root"
    model_ov = _tiny_model_overrides()
    cpu = torch.device("cpu")

    stable = train(
        root,
        run="core-s1",
        overrides={
            "batch_size": 8,
            "lr": {"transform": 1e-3, "restorer": 3e-3, "surr": 3e-3, "res": 3e-3},
            "warmup_steps": 2,
            "schedule": "constant",
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 4,
            "run.steps": 16,
            "run.log_every": 8,
            "run.validate_every": 8,
            "run.checkpoint_every": 16,
            "run.upload_every": 16,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert stable.step == 16
    assert (root / "runs" / "core-s1" / "best.pt").is_file()
    assert (root / "runs" / "core-s1" / "gallery.png").is_file()
    assert "dib_bits/c8_k4" in stable.last_validation
    assert "c_eff/c8_k4" in stable.last_validation
    assert "ora_rec/c8_k4" in stable.last_validation
    assert "gap/c8_k4" in stable.last_validation

    cooldown = train(
        root,
        run="core-s1-cd",
        source="core-s1",
        load_optimizer=True,
        overrides={
            "batch_size": 8,
            "lr": {"transform": 1e-3, "restorer": 3e-3, "surr": 3e-3, "res": 3e-3},
            "warmup_steps": 0,
            "schedule": "linear",
            "min_lr_ratio": 0.01,
            "validation_batches": 1,
            "compile": False,
            "gallery_samples": 4,
            "run.steps": 8,
            "run.log_every": 4,
            "run.validate_every": 4,
            "run.checkpoint_every": 8,
            "run.upload_every": 8,
        },
        model_overrides=model_ov,
        upload=False,
        images_path=images_path,
        device=cpu,
    )
    assert cooldown.step == 8
    assert (root / "runs" / "core-s1-cd" / "best.pt").is_file()
    assert (root / "runs" / "core-s1-cd" / "gallery.png").is_file()
