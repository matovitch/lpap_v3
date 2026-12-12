"""Exact resume round-trip tests (with and without EMA)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.resolver import ResolverConfig
from lpap.runtime import checkpoint
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.surrogate import SurrogateConfig
from lpap.train import LPAPTask, TrainConfig


def _tiny_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        pairs=(
            PairSpec("c8_k4", 8, 4, 11),
            PairSpec("c16_k4", 16, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        energizer_blocks=1,
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2),
    )


def _tiny_dataset(device: torch.device) -> ImageSet:
    gen = torch.Generator(device="cpu").manual_seed(9)
    images = torch.randint(0, 256, (48, 1, 8, 8), dtype=torch.uint8, generator=gen)
    return ImageSet(images, device)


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


@pytest.mark.parametrize("ema_decay", [0.0, 0.8])
def test_resume_round_trip_exact(tmp_path: Path, ema_decay: float) -> None:
    model = _tiny_model()
    device = torch.device("cpu")
    dataset = _tiny_dataset(device)
    cfg = TrainConfig(
        batch_size=8,
        learning_rate=1e-3,
        warmup_steps=2,
        min_lr_ratio=0.1,
        schedule="constant",
        ema_decay=ema_decay,
        weight_decay=0.01,
        grad_clip=1.0,
        enc_res_ce_weight=0.01,
        dib_weight_ema_decay=0.99,
        dib_weight_temp=1.0,
        validation_batches=1,
        seed=7,
        compile=False,
        gallery_samples=4,
        run=RunConfig(
            name="resume-tiny",
            steps=10,
            budget_minutes=5.0,
            log_every=1,
            validate_every=5,
            checkpoint_every=5,
            upload_every=0,
        ),
    )
    torch.manual_seed(42)
    task = LPAPTask(model, cfg, dataset, device=device)
    for _ in range(4):
        task.train_step()

    ckpt_path = tmp_path / f"last_ema_{ema_decay}.pt"
    checkpoint.save(task.state_dict(), ckpt_path)
    eval_before = task.weights()
    raw_before = task.state_dict()["weights"]
    dib_ema_before = {name: value.detach().clone() for name, value in task._dib_bits_ema.items()}
    rec_w_before = {name: value.detach().clone() for name, value in task._rec_w.items()}

    expected_losses = [float(task.train_step()["loss/total"]) for _ in range(3)]
    expected_eval_final = task.weights()
    expected_raw_final = task.state_dict()["weights"]

    torch.manual_seed(99)
    resumed = LPAPTask(model, cfg, dataset, device=device)
    resumed.load_state_dict(checkpoint.load(ckpt_path))
    _assert_weights_equal(resumed.weights(), eval_before)
    _assert_weights_equal(resumed.state_dict()["weights"], raw_before)
    assert resumed._dib_bits_ema.keys() == dib_ema_before.keys()
    for name, value in dib_ema_before.items():
        assert torch.equal(resumed._dib_bits_ema[name].cpu(), value.cpu())
    assert resumed._rec_w.keys() == rec_w_before.keys()
    for name, value in rec_w_before.items():
        assert torch.equal(resumed._rec_w[name].cpu(), value.cpu())

    resumed_losses = [float(resumed.train_step()["loss/total"]) for _ in range(3)]
    assert resumed_losses == pytest.approx(expected_losses, rel=0.0, abs=1e-6)
    _assert_weights_equal(resumed.weights(), expected_eval_final)
    _assert_weights_equal(resumed.state_dict()["weights"], expected_raw_final)
