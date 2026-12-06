"""Phase 3a: distill a single layout-agnostic energizer against the frozen Phase 2 full-stack energy ``e_ll``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.data import ImageSet
from lpap.losses import signal_l2
from lpap.pca import PCATeacher
from lpap.runtime.config import ModelConfig, load, to_dict
from lpap.runtime.optim import learning_rate, make_optimizer
from lpap.runtime.run import BEST, ProgressFn, RunConfig, RunResult
from lpap.runtime.run import run as run_loop
from lpap.stages._common import (
    autocast,
    build_energizer,
    build_geometries,
    build_lifters,
    build_renderer,
    build_resolvers,
    build_restorers,
    default_device,
    eval_context,
    evaluate_tier_exact,
    extract_weights,
    fetch_checkpoint,
    load_dataset,
    lossless_pair,
    lossy_pairs,
    make_store,
    maybe_compile,
    resolve_configs,
    set_lr,
    verify_model_match,
)


@dataclass(frozen=True)
class Phase3aConfig:
    batch_size: int
    optimizer: str
    learning_rate: float
    warmup_steps: int
    min_lr_ratio: float
    weight_decay: float
    grad_clip: float
    ce_weight_power: float
    validation_batches: int
    seed: int
    compile: bool
    run: RunConfig
    decay_start_step: int | None = None


class Phase3aTask:
    """Pure L2 distillation ``energizer(x) → e_ll`` with downstream exact-LPAP validation checks."""

    best_metric = "loss/energy_mse"

    def __init__(
        self,
        model: ModelConfig,
        config: Phase3aConfig,
        dataset: ImageSet,
        phase2_weights: dict[str, Any],
        *,
        device: torch.device,
        use_triton: bool = True,
    ) -> None:
        verify_model_match(phase2_weights, model, label="phase2 checkpoint")
        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device
        self.use_triton = use_triton

        self.pca = PCATeacher.from_payload(phase2_weights["pca"], device=device).eval()
        self.lifters = build_lifters(model, self.pca.slice_widths, device)
        self.lifters.load_state_dict(phase2_weights["lifters"])
        self.lifters.eval()
        for param in (*self.pca.parameters(), *self.lifters.parameters()):
            param.requires_grad_(False)

        # Frozen Phase 2 backend kept solely for downstream exact-LPAP validation diagnostics.
        self.lossy_specs = lossy_pairs(model)
        self.lossless_spec = lossless_pair(model)
        self.geometries = build_geometries(model, device)
        self.resolvers = build_resolvers(model, self.geometries, device)
        self.resolvers.load_state_dict(phase2_weights["resolvers"])
        self.restorers = build_restorers(model, device)
        self.restorers.load_state_dict(phase2_weights["restorers"])
        self.renderer = build_renderer(model, device)
        self.renderer.load_state_dict(phase2_weights["renderer"])
        for mod in (self.resolvers, self.restorers, self.renderer):
            mod.eval()
            for param in mod.parameters():
                param.requires_grad_(False)

        self.energizer = build_energizer(model, device)
        self._run_energizer = maybe_compile(self.energizer, enabled=config.compile, device=device)

        self.trainable_modules: tuple[nn.Module, ...] = (self.energizer,)
        self.all_params = list(self.energizer.parameters())
        self.optimizer = make_optimizer(
            self.all_params,
            kind=config.optimizer,
            lr=config.learning_rate,
            warmup_steps=config.warmup_steps,
            weight_decay=config.weight_decay,
        )
        if hasattr(self.optimizer, "train"):
            self.optimizer.train()

        self.step_count = 0
        self.rng = torch.Generator(device="cpu").manual_seed(config.seed)

    @torch.no_grad()
    def teacher_energy(self, signals: torch.Tensor) -> torch.Tensor:
        slices, _ = self.pca.slices_and_targets(signals)
        with autocast(self.device):
            return self.lifters(slices)[-1]

    def compute_batch_loss(self, signals: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target_e = self.teacher_energy(signals)
        with autocast(self.device):
            pred_e = self._run_energizer(signals)
            loss = signal_l2(pred_e, target_e)
        pred_fp32 = pred_e.detach().float()
        tgt_fp32 = target_e.detach().float()
        rel_l2 = (pred_fp32 - tgt_fp32).square().mean() / tgt_fp32.square().mean().clamp_min(1e-12)
        metrics: dict[str, torch.Tensor] = {
            "loss/energy_mse": loss.detach(),
            "energy_rel_l2": rel_l2,
            "energy_mean/hat": pred_fp32.mean(),
            "energy_std/hat": pred_fp32.std(unbiased=False),
            "energy_mean/target": tgt_fp32.mean(),
            "energy_std/target": tgt_fp32.std(unbiased=False),
        }
        return loss, metrics

    def train_step(self) -> Mapping[str, torch.Tensor | float]:
        if self.config.optimizer == "adamw":
            set_lr(self.optimizer, learning_rate(self.config, self.step_count))
        signals = self.dataset.sample_train(self.config.batch_size, self.rng)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_batch_loss(signals)
        loss.backward()
        if self.config.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.all_params, self.config.grad_clip)
            metrics["grad_norm"] = grad_norm.detach()
        self.optimizer.step()
        self.step_count += 1
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    @torch.no_grad()
    def validate(self) -> Mapping[str, float]:
        totals: dict[str, float] = {}
        val_batches = self.dataset.validation_batches(self.config.batch_size, self.config.validation_batches)
        batches = max(len(val_batches), 1)

        with eval_context(self.trainable_modules, self.optimizer):
            for signals in val_batches:
                target_e = self.teacher_energy(signals)
                with autocast(self.device):
                    pred_e = self.energizer(signals)
                    mse = signal_l2(pred_e, target_e)
                    pred_fp32 = pred_e.float()
                    tgt_fp32 = target_e.float()
                    batch_metrics: dict[str, torch.Tensor] = {
                        "loss/energy_mse": mse,
                        "energy_rel_l2": (pred_fp32 - tgt_fp32).square().mean()
                        / tgt_fp32.square().mean().clamp_min(1e-12),
                        "energy_mean/hat": pred_fp32.mean(),
                        "energy_std/hat": pred_fp32.std(unbiased=False),
                    }
                    # Downstream exact-LPAP check through frozen Phase 2 backend.
                    tier_recs: list[torch.Tensor] = []
                    for spec in self.lossy_specs:
                        name = spec.name
                        _, tier_m = evaluate_tier_exact(
                            pred_e,
                            signals,
                            self.geometries[name],
                            surrogate=None,
                            resolver=self.resolvers[name],
                            restorer=self.restorers[name],
                            renderer=self.renderer,
                            ce_weight_power=self.config.ce_weight_power,
                            use_triton=self.use_triton,
                        )
                        tier_recs.append(tier_m["rec"])
                        batch_metrics[f"rec_vs_x/{name}"] = tier_m["rec"]
                    mse_ll = signal_l2(self.renderer(pred_e), signals)
                    tier_recs.append(mse_ll)
                    batch_metrics[f"rec_vs_x/{self.lossless_spec.name}"] = mse_ll
                    batch_metrics["rec_vs_x/mean"] = torch.stack(tier_recs).mean()

                for key, val in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(val.item()) / batches
        return totals

    def _raw_weights(self) -> dict[str, Any]:
        return {
            "stage": "phase3a",
            "model": to_dict(self.model),
            "energizer": {k: v.detach().cpu().clone() for k, v in self.energizer.state_dict().items()},
        }

    def weights(self) -> dict[str, Any]:
        with eval_context(self.trainable_modules, self.optimizer):
            return self._raw_weights()

    def state_dict(self) -> dict[str, Any]:
        return {
            "weights": self._raw_weights(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self.step_count,
            "rng": self.rng.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        w = state["weights"]
        verify_model_match(w, self.model, label="phase3a resume checkpoint")
        self.energizer.load_state_dict(w["energizer"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_count = int(state["step_count"])
        self.rng.set_state(state["rng"])


def train(
    root: str | Path,
    *,
    run: str,
    phase2_source: str | Path,
    phase2_file: str = BEST,
    overrides: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    storage_overrides: dict[str, Any] | None = None,
    upload: bool = True,
    images_path: Path | None = None,
    progress: ProgressFn | None = None,
    device: torch.device | None = None,
) -> RunResult:
    root = Path(root)
    device = device or default_device()
    model, storage = resolve_configs(model_overrides, storage_overrides)
    config = load(Phase3aConfig, "phase3a", overrides)
    store = make_store(root, storage, upload=upload)
    phase2_weights = extract_weights(fetch_checkpoint(store, phase2_source, default_file=phase2_file))
    dataset = load_dataset(root, model, storage, device, images_path=images_path)
    task = Phase3aTask(model, config, dataset, phase2_weights, device=device)
    return run_loop(
        task,
        run=run,
        config={
            "stage": "phase3a",
            "model": to_dict(model),
            "phase3a": to_dict(config),
            "phase2_source": str(phase2_source),
        },
        run_config=config.run,
        store=store,
        progress=progress,
    )
