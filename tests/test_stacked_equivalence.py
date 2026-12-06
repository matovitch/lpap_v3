"""Stage A test: Phase 2 batched 10-pass forward equals 10 naive separate passes in loss AND gradients."""

from __future__ import annotations

import copy

import torch

from lpap.codec import decoded_energy, frontend, resolver_through, surrogate_through
from lpap.data import ImageSet
from lpap.geometry import PairSpec
from lpap.losses import probe_ce, signal_l2, surrogate_ce
from lpap.lpap import exact_code
from lpap.pca import PCATeacher
from lpap.resmlp import ResMLPConfig
from lpap.resolver import ResolverConfig
from lpap.runtime.config import ModelConfig
from lpap.runtime.run import RunConfig
from lpap.stages.phase2 import Phase2Config, Phase2Task
from lpap.surrogate import SurrogateConfig


def _naive_10pass_loss(task: Phase2Task, signals: torch.Tensor) -> torch.Tensor:
    """Reference implementation: 10 completely separate passes (4 + 3 + 2 + 1), zero batch stacking."""
    slices, targets = task.pca.slices_and_targets(signals)
    prefixes = task.lifters(slices)
    rung_count = len(task.pair_names)
    rec_losses: list[torch.Tensor] = []
    surr_ce_total = signals.new_zeros((), dtype=torch.float32)
    res_ce_total = signals.new_zeros((), dtype=torch.float32)

    for tier_idx, spec in enumerate(task.lossy_specs):
        name = spec.name
        geometry = task.geometries[name]
        pair_mses: list[torch.Tensor] = []
        s_ces: list[torch.Tensor] = []
        r_ces: list[torch.Tensor] = []
        for prefix_idx in range(tier_idx, rung_count):
            energy = prefixes[prefix_idx]
            tokens = geometry.fold(energy)
            code = exact_code(energy, geometry, use_triton=False)
            s_logits_through = surrogate_through(task.surrogates[name], tokens)
            inputs = frontend(tokens, code, geometry, s_logits_through)
            p_logits_through = resolver_through(task.resolvers[name], inputs)
            dec_e = decoded_energy(inputs, p_logits_through, geometry)
            x_hat = task.renderer(task.restorers[name](dec_e))

            pair_mses.append(signal_l2(x_hat, targets[tier_idx]))
            s_ces.append(surrogate_ce(task.surrogates[name](tokens.detach()), code, power=task.config.ce_weight_power))
            r_ces.append(
                probe_ce(
                    task.resolvers[name](inputs.amplitudes.detach(), inputs.dib_weights.detach()),
                    code,
                    power=task.config.ce_weight_power,
                )
            )
        rec_losses.append(torch.stack(pair_mses).mean())
        surr_ce_total = surr_ce_total + torch.stack(s_ces).mean()
        res_ce_total = res_ce_total + torch.stack(r_ces).mean()

    rec_losses.append(signal_l2(task.renderer(prefixes[-1]), targets[-1]))
    rec_mean = torch.stack(rec_losses).sum() / rung_count
    return (
        rec_mean + task.config.surrogate_loss_weight * surr_ce_total + task.config.resolver_loss_weight * res_ce_total
    )


def test_stacked_10pass_matches_naive_10pass_loss_and_grads() -> None:
    torch.manual_seed(0)
    model = ModelConfig(
        value_count=64,
        image_side=8,
        normalize=False,
        rung_widths=(16, 32, 48, 64),
        lifter_blocks=(2, 1, 1, 1),
        restorer_blocks=(1, 1, 1),
        renderer_blocks=1,
        energizer_blocks=2,
        resmlp=ResMLPConfig(d_model=64, d_ff=128),
        surrogate=SurrogateConfig(hidden_dim=16, layer_count=1, head_count=2, rms_eps=1e-6),
        resolver=ResolverConfig(hidden_dim=16, layer_count=1, head_count=2, position=False),
        pairs=(
            PairSpec("c8_k4", bucket_count=8, k_max=4, permutation_seed=11),
            PairSpec("c16_k4", bucket_count=16, k_max=4, permutation_seed=22),
            PairSpec("c32_k4", bucket_count=32, k_max=4, permutation_seed=33),
            PairSpec("lossless", bucket_count=64, k_max=1),
        ),
    )
    raw = torch.randint(0, 256, (64, 1, 8, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    dataset = ImageSet(raw, "cpu", normalize=False)
    pca = PCATeacher.fit(dataset.iter_train(32), model.rung_widths)
    cfg = Phase2Config(
        batch_size=8,
        optimizer="adamw",
        learning_rate=1e-3,
        warmup_steps=0,
        min_lr_ratio=0.1,
        weight_decay=0.0,
        grad_clip=0.0,
        ce_weight_power=2.0,
        surrogate_loss_weight=0.05,
        resolver_loss_weight=0.05,
        validation_batches=1,
        seed=0,
        compile=False,
        gallery_samples=4,
        run=RunConfig(
            steps=10, budget_minutes=5.0, log_every=5, validate_every=5, checkpoint_every=10, upload_every=10
        ),
    )

    task_fast = Phase2Task(model, cfg, dataset, pca, device=torch.device("cpu"), use_triton=False)
    # Perturb zero-init heads slightly so all 4 prefixes have distinct scales & nontrivial deltas.
    with torch.no_grad():
        for name in ("c16_k4", "c32_k4", "lossless"):
            head = task_fast.lifters.lifters[name].out_head
            assert head is not None
            head.weight.normal_(0.0, 0.05)

    task_ref = copy.deepcopy(task_fast)
    signals = dataset.sample_train(8, torch.Generator().manual_seed(7))

    loss_fast, _ = task_fast.compute_batch_loss(signals)
    loss_fast.backward()

    loss_ref = _naive_10pass_loss(task_ref, signals)
    loss_ref.backward()

    assert torch.isclose(loss_fast, loss_ref, atol=1e-5, rtol=1e-5), f"{loss_fast.item()} vs {loss_ref.item()}"
    for (n1, p1), (n2, p2) in zip(
        [(n, p) for m in task_fast.trainable_modules for n, p in m.named_parameters()],
        [(n, p) for m in task_ref.trainable_modules for n, p in m.named_parameters()],
        strict=True,
    ):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"grad mismatch on {n1}"
