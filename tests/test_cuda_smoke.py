"""CUDA bf16 + torch.compile + Triton smoke tests and fp32 precision contract checks."""

from __future__ import annotations

import math

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.pca import PCATeacher
from lpap.resmlp import LifterStack, ResMLP, ResMLPConfig
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SurrogateConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 + compile smoke tests")


def _small_cuda_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
        image_side=8,
        normalize=False,
        pairs=(
            PairSpec("c16_k4", 16, 4, 11),
            PairSpec("c32_k4", 32, 4, 22),
            PairSpec("lossless", 64, 1),
        ),
        rung_widths=(16, 32, 64),
        lifter_blocks=(2, 1, 1),
        restorer_blocks=(1, 1),
        renderer_blocks=1,
        energizer_blocks=2,
        resmlp=ResMLPConfig(d_model=64, d_ff=128),
        surrogate=SurrogateConfig(hidden_dim=32, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=32, layer_count=1, head_count=2, position=False),
    )


def test_resmlp_and_lifter_output_fp32_under_bf16_autocast():
    device = torch.device("cuda")
    cfg = ResMLPConfig(d_model=64, d_ff=128)
    net = ResMLP(64, 2, cfg).to(device)
    lifters = LifterStack(("c16", "c32", "ll"), (16, 16, 32), (2, 1, 1), cfg).to(device)

    x = torch.randn(8, 64, device=device)
    slices = (torch.randn(8, 16, device=device), torch.randn(8, 16, device=device), torch.randn(8, 32, device=device))

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = net(x)
        prefixes = lifters(slices)

    assert out.dtype == torch.float32
    assert all(p.dtype == torch.float32 for p in prefixes)


def test_cuda_bf16_compile_phase2_and_phase3b_smoke():
    device = torch.device("cuda")
    model = _small_cuda_model()
    raw = torch.randint(0, 256, (64, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    dataset = ImageSet(raw, device, normalize=False)
    pca = PCATeacher.fit(dataset.iter_train(32), model.rung_widths).to(device)
    run_cfg = RunConfig(
        steps=3,
        budget_minutes=5.0,
        log_every=1,
        validate_every=3,
        checkpoint_every=3,
        upload_every=0,
    )

    p2_cfg = Phase2Config(
        batch_size=16,
        optimizer="adamw",
        learning_rate=3e-4,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=1.0,
        resolver_loss_weight=1.0,
        validation_batches=2,
        seed=0,
        compile=True,
        gallery_samples=4,
        run=run_cfg,
    )
    p2_task = Phase2Task(model, p2_cfg, dataset, pca, device=device, use_triton=True)
    for _ in range(3):
        m = p2_task.train_step()
        assert math.isfinite(float(m["loss/total"]))
    val2 = p2_task.validate()
    assert math.isfinite(val2["rec/mean"])

    p3b_cfg = Phase3bConfig(
        batch_size=16,
        optimizer="adamw",
        learning_rate=3e-4,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=1.0,
        resolver_loss_weight=1.0,
        validation_batches=2,
        seed=0,
        compile=True,
        gallery_samples=4,
        run=run_cfg,
    )
    p3b_task = Phase3bTask(model, p3b_cfg, dataset, from_scratch=True, device=device, use_triton=True)
    for _ in range(3):
        m = p3b_task.train_step()
        assert math.isfinite(float(m["loss/total"]))
    val3b = p3b_task.validate()
    assert math.isfinite(val3b["rec/mean"])
