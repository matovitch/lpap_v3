"""CUDA bf16 + torch.compile + Triton smoke tests and fp32 precision contract checks."""

from __future__ import annotations

import gc
import math
import os

# Keep TorchInductor compilation single-threaded so small-RAM hosts (16 GiB) do not OOM.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import pytest
import torch

from lpap.data import ImageSet
from lpap.geometry import PairGeometry, PairSpec
from lpap.lpap import exact_code
from lpap.pca import PCATeacher
from lpap.resmlp import LifterStack, ResMLP
from lpap.resolver import Resolver, ResolverConfig
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.stages.phase3b import Phase3bConfig, Phase3bTask
from lpap.surrogate import SoftLPAPSurrogate, SurrogateConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 + compile smoke tests")


def _small_cuda_model() -> ModelConfig:
    return ModelConfig(
        value_count=64,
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
        resmlp_d_ff=128,
        surrogate=SurrogateConfig(),
        resolver=ResolverConfig(hidden_dim=32, layer_count=1, head_count=2),
    )


def test_resmlp_fp32_energy_matches_exact_lpap_codes():
    device = torch.device("cuda")
    torch.manual_seed(0)
    energizer = ResMLP(64, 2, 128, projected=True).to(device).eval()
    lifters = LifterStack(("c16", "c32", "ll"), (2, 1, 1), 64, 128).to(device).eval()
    geometry = PairGeometry(PairSpec("c16_k4", 16, 4, 11), 64).to(device)

    x = torch.randn(16, 64, device=device)
    residuals = (
        torch.randn(16, 64, device=device),
        torch.randn(16, 64, device=device),
        torch.randn(16, 64, device=device),
    )

    with torch.no_grad():
        # Energy producers run in fp32 outside autocast (FOUNDATION §1).
        e_out = energizer(x)
        prefixes = lifters(residuals)
        assert e_out.dtype == torch.float32
        assert all(p.dtype == torch.float32 for p in prefixes)

        # Exact LPAP produces identical codes whether called directly or inside an autocast region.
        code_fp32 = exact_code(e_out, geometry)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            code_in_autocast = exact_code(e_out, geometry)
        assert torch.equal(code_fp32.sources, code_in_autocast.sources)
        assert torch.equal(code_fp32.amplitudes, code_in_autocast.amplitudes)


def test_cuda_bf16_compile_phase2_and_phase3b_smoke():
    torch._inductor.config.compile_threads = 1
    device = torch.device("cuda")
    model = _small_cuda_model()
    raw = torch.randint(0, 256, (64, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    dataset = ImageSet(raw, device)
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
        learning_rate=3e-4,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        validation_batches=2,
        seed=0,
        compile=True,
        gallery_samples=4,
        run=run_cfg,
    )
    p2_task = Phase2Task(model, p2_cfg, dataset, pca, device=device)
    for _ in range(3):
        m = p2_task.train_step()
        assert math.isfinite(float(m["loss/total"]))
    val2 = p2_task.validate()
    assert math.isfinite(val2["rec/mean"])

    # Release Phase 2 compiled graphs & inductor caches before compiling Phase 3b on tight-RAM hosts.
    del p2_task
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    p3b_cfg = Phase3bConfig(
        batch_size=16,
        learning_rate=3e-4,
        warmup_steps=1,
        min_lr_ratio=0.1,
        weight_decay=0.01,
        grad_clip=1.0,
        validation_batches=2,
        seed=0,
        compile=True,
        gallery_samples=4,
        run=run_cfg,
    )
    p3b_task = Phase3bTask(model, p3b_cfg, dataset, from_scratch=True, device=device)
    for _ in range(3):
        m = p3b_task.train_step()
        assert math.isfinite(float(m["loss/total"]))
    val3b = p3b_task.validate()
    assert math.isfinite(val3b["rec/mean"])
    del p3b_task
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


def test_soft_lpap_compiled_matches_eager_under_bf16_autocast():
    device = torch.device("cuda")
    torch.manual_seed(0)
    geom = PairGeometry(PairSpec("c16_k4", 16, 4, 11), 64).to(device)
    cfg = SurrogateConfig(tau=0.05, grad_scale=0.2)
    eager = SoftLPAPSurrogate(geom, cfg, compile_step=False).to(device)
    compiled = SoftLPAPSurrogate(geom, cfg, compile_step=True).to(device)

    for batch_size in (1, 4, 16):
        tokens = torch.randn(batch_size, geom.bucket_count, geom.probe_count, device=device)
        t_eager = tokens.clone().requires_grad_(True)
        t_comp = tokens.clone().requires_grad_(True)
        weight = torch.randn(batch_size, geom.bucket_count, geom.class_count, device=device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_eager = eager(t_eager)
            out_comp = compiled(t_comp)

        assert out_eager.dtype == torch.float32
        assert out_comp.dtype == torch.float32
        p_eager = torch.softmax(out_eager, dim=-1)
        p_comp = torch.softmax(out_comp, dim=-1)
        assert torch.allclose(p_comp, p_eager, atol=1e-5, rtol=1e-4)

        (p_eager * weight).sum().backward()
        (p_comp * weight).sum().backward()
        assert t_eager.grad is not None and t_comp.grad is not None
        assert torch.isfinite(t_comp.grad).all()
        assert torch.allclose(t_comp.grad, t_eager.grad, atol=1e-4, rtol=1e-3)

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


def test_resolver_compiled_matches_eager_under_bf16_autocast():
    torch._inductor.config.compile_threads = 1
    device = torch.device("cuda")
    torch.manual_seed(0)
    geom = PairGeometry(PairSpec("c16_k4", 16, 4, 11), 64).to(device)
    cfg = ResolverConfig(hidden_dim=32, layer_count=1, head_count=2, sinkhorn_iters=8)
    eager = Resolver(geom, cfg).to(device)
    compiled = torch.compile(eager)

    energy = torch.randn(16, 64, device=device)
    code = exact_code(energy, geom)
    a_e = code.amplitudes.clone().requires_grad_(True)
    w_e = torch.nn.functional.one_hot(code.dibs, geom.k_max).float().requires_grad_(True)
    a_c = a_e.detach().clone().requires_grad_(True)
    w_c = w_e.detach().clone().requires_grad_(True)
    grad_w = torch.randn(16, geom.bucket_count, geom.probe_count, device=device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_e = eager(a_e, w_e)
        out_c = compiled(a_c, w_c)

    assert out_e.dtype == torch.float32
    assert out_c.dtype == torch.float32
    assert torch.allclose(out_c, out_e, atol=2e-2, rtol=2e-2)

    (out_e * grad_w).sum().backward()
    g_params_e = [p.grad.detach().clone() for p in eager.parameters() if p.grad is not None]
    eager.zero_grad(set_to_none=True)
    (out_c * grad_w).sum().backward()
    g_params_c = [p.grad.detach().clone() for p in eager.parameters() if p.grad is not None]
    eager.zero_grad(set_to_none=True)

    assert a_c.grad is not None and torch.isfinite(a_c.grad).all()
    assert w_c.grad is not None and torch.isfinite(w_c.grad).all()
    assert torch.allclose(a_c.grad, a_e.grad, atol=5e-2, rtol=5e-2)
    assert len(g_params_e) == len(g_params_c)
    for ge, gc_ in zip(g_params_e, g_params_c, strict=True):
        assert torch.isfinite(ge).all()
        assert torch.isfinite(gc_).all()

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
