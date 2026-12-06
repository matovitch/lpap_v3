"""Phase 3b: raw end-to-end joint fine-tuning (energizer + surrogates + resolvers + restorers + renderer)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.codec import decoded_energy, frontend, resolver_through, surrogate_through
from lpap.data import ImageSet
from lpap.losses import accuracies, amplitude_weights, probe_ce, signal_l2, surrogate_ce
from lpap.lpap import exact_code
from lpap.runtime.config import ModelConfig, load, to_dict
from lpap.runtime.optim import learning_rate, make_optimizer
from lpap.runtime.run import BEST, ProgressFn, RunConfig, RunResult
from lpap.runtime.run import run as run_loop
from lpap.stages._common import (
    autocast,
    build_energizer,
    build_geometries,
    build_renderer,
    build_resolvers,
    build_restorers,
    build_surrogates,
    default_device,
    eval_context,
    evaluate_tier_exact,
    extract_weights,
    fetch_checkpoint,
    kept_energy_share,
    load_dataset,
    lossless_pair,
    lossy_pairs,
    make_store,
    maybe_compile,
    resolve_configs,
    resolver_inputs_detached,
    set_lr,
    support_entropy,
    verify_model_match,
    write_signal_gallery,
)


@dataclass(frozen=True)
class Phase3bConfig:
    batch_size: int
    optimizer: str
    learning_rate: float
    warmup_steps: int
    min_lr_ratio: float
    weight_decay: float
    grad_clip: float
    ce_weight_power: float
    surrogate_loss_weight: float
    resolver_loss_weight: float
    validation_batches: int
    seed: int
    compile: bool
    gallery_samples: int
    run: RunConfig
    decay_start_step: int | None = None


class Phase3bTask:
    """End-to-end raw signal L2 fine-tuning on ``{c128, c256, c512, lossless}`` (equal 1/4 weights)."""

    best_metric = "rec/mean"

    def __init__(
        self,
        model: ModelConfig,
        config: Phase3bConfig,
        dataset: ImageSet,
        *,
        phase2_weights: dict[str, Any] | None = None,
        phase3a_weights: dict[str, Any] | None = None,
        from_scratch: bool = False,
        device: torch.device,
        use_triton: bool = True,
    ) -> None:
        if not from_scratch and (phase2_weights is None or phase3a_weights is None):
            raise ValueError(
                "Phase3bTask requires both phase2_weights and phase3a_weights unless from_scratch=True is explicitly set"
            )
        if from_scratch and (phase2_weights is not None or phase3a_weights is not None):
            raise ValueError("Phase3bTask with from_scratch=True cannot also receive phase2_weights or phase3a_weights")
        if phase2_weights is not None:
            verify_model_match(phase2_weights, model, label="phase2 checkpoint")
        if phase3a_weights is not None:
            verify_model_match(phase3a_weights, model, label="phase3a checkpoint")

        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device
        self.use_triton = use_triton

        self.lossy_specs = lossy_pairs(model)
        self.lossless_spec = lossless_pair(model)
        self.geometries = build_geometries(model, device)

        self.energizer = build_energizer(model, device)
        self.surrogates = build_surrogates(model, self.geometries, device)
        self.resolvers = build_resolvers(model, self.geometries, device)
        self.restorers = build_restorers(model, device)
        self.renderer = build_renderer(model, device)

        if phase3a_weights is not None:
            self.energizer.load_state_dict(phase3a_weights["energizer"])
        if phase2_weights is not None:
            self.surrogates.load_state_dict(phase2_weights["surrogates"])
            self.resolvers.load_state_dict(phase2_weights["resolvers"])
            self.restorers.load_state_dict(phase2_weights["restorers"])
            self.renderer.load_state_dict(phase2_weights["renderer"])

        self._run_energizer = maybe_compile(self.energizer, enabled=config.compile, device=device)
        self._run_surrogates = {
            name: maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.surrogates.items()
        }
        self._run_resolvers = {
            name: maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.resolvers.items()
        }
        self._run_restorers = {
            name: maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.restorers.items()
        }
        self._run_renderer = maybe_compile(self.renderer, enabled=config.compile, device=device)

        self.trainable_modules: tuple[nn.Module, ...] = (
            self.energizer,
            self.surrogates,
            self.resolvers,
            self.restorers,
            self.renderer,
        )
        self.all_params = [p for m in self.trainable_modules for p in m.parameters()]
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

    def compute_batch_loss(self, signals: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rung_count = len(self.model.pairs)
        with autocast(self.device):
            energy = self._run_energizer(signals)
            e_fp32 = energy.detach().float()
            metrics: dict[str, torch.Tensor] = {
                "energy_mean": e_fp32.mean(),
                "energy_std": e_fp32.std(unbiased=False),
            }

            rec_losses: list[torch.Tensor] = []
            surr_ce_total = signals.new_zeros((), dtype=torch.float32)
            res_ce_total = signals.new_zeros((), dtype=torch.float32)

            for spec in self.lossy_specs:
                name = spec.name
                geometry = self.geometries[name]
                tokens = geometry.fold(energy)
                code = exact_code(energy, geometry, use_triton=self.use_triton)
                s_logits_through = surrogate_through(self.surrogates[name], tokens)
                inputs = frontend(tokens, code, geometry, s_logits_through)
                p_logits_through = resolver_through(self.resolvers[name], inputs)
                dec_e = decoded_energy(inputs, p_logits_through, geometry)
                x_hat = self._run_renderer(self._run_restorers[name](dec_e))

                mse = signal_l2(x_hat, signals)
                rec_losses.append(mse)
                metrics[f"rec/{name}"] = mse.detach()

                s_logits_det = self._run_surrogates[name](tokens.detach())
                amp_det, dib_w_det = resolver_inputs_detached(inputs)
                p_logits_det = self._run_resolvers[name](amp_det, dib_w_det)
                s_ce = surrogate_ce(s_logits_det, code, power=self.config.ce_weight_power)
                r_ce = probe_ce(p_logits_det, code, power=self.config.ce_weight_power)
                surr_ce_total = surr_ce_total + s_ce
                res_ce_total = res_ce_total + r_ce

                weights = amplitude_weights(code, self.config.ce_weight_power)
                s_acc, s_wacc = accuracies(s_logits_det, code.local_classes, weights)
                r_acc, r_wacc = accuracies(p_logits_det, code.probes, weights)
                metrics[f"surr_ce/{name}"] = s_ce.detach()
                metrics[f"res_ce/{name}"] = r_ce.detach()
                metrics[f"surr_acc/{name}"] = s_acc
                metrics[f"surr_wacc/{name}"] = s_wacc
                metrics[f"res_acc/{name}"] = r_acc
                metrics[f"res_wacc/{name}"] = r_wacc
                metrics[f"kept_share/{name}"] = kept_energy_share(code, energy)
                metrics[f"support_entropy/{name}"] = support_entropy(code, self.model.value_count)

            x_hat_ll = self._run_renderer(energy)
            mse_ll = signal_l2(x_hat_ll, signals)
            rec_losses.append(mse_ll)
            metrics[f"rec/{self.lossless_spec.name}"] = mse_ll.detach()

            rec_mean = torch.stack(rec_losses).sum() / rung_count
            total = (
                rec_mean
                + self.config.surrogate_loss_weight * surr_ce_total
                + self.config.resolver_loss_weight * res_ce_total
            )

        metrics["loss/total"] = total.detach()
        metrics["loss/rec"] = rec_mean.detach()
        metrics["loss/surr_ce"] = surr_ce_total.detach()
        metrics["loss/res_ce"] = res_ce_total.detach()
        metrics["rec/mean"] = rec_mean.detach()
        return total, metrics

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
                with autocast(self.device):
                    energy = self.energizer(signals)
                    e_fp32 = energy.float()
                    batch_metrics: dict[str, torch.Tensor] = {
                        "energy_mean": e_fp32.mean(),
                        "energy_std": e_fp32.std(unbiased=False),
                    }
                    tier_recs: list[torch.Tensor] = []
                    for spec in self.lossy_specs:
                        name = spec.name
                        _, tier_m = evaluate_tier_exact(
                            energy,
                            signals,
                            self.geometries[name],
                            surrogate=self.surrogates[name],
                            resolver=self.resolvers[name],
                            restorer=self.restorers[name],
                            renderer=self.renderer,
                            ce_weight_power=self.config.ce_weight_power,
                            use_triton=self.use_triton,
                        )
                        tier_recs.append(tier_m["rec"])
                        for key, val in tier_m.items():
                            batch_metrics[f"{key}/{name}"] = val
                    mse_ll = signal_l2(self.renderer(energy), signals)
                    tier_recs.append(mse_ll)
                    batch_metrics[f"rec/{self.lossless_spec.name}"] = mse_ll
                    batch_metrics["rec/mean"] = torch.stack(tier_recs).mean()

                for key, val in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(val.item()) / batches
        return totals

    @torch.no_grad()
    def gallery(self, path: Path) -> None:
        signals = self.dataset.batch(self.dataset.validation[: self.config.gallery_samples])
        with eval_context(self.trainable_modules, self.optimizer):
            with autocast(self.device):
                energy = self.energizer(signals)
                columns = [signals]
                for spec in self.lossy_specs:
                    name = spec.name
                    recon, _ = evaluate_tier_exact(
                        energy,
                        signals,
                        self.geometries[name],
                        surrogate=None,
                        resolver=self.resolvers[name],
                        restorer=self.restorers[name],
                        renderer=self.renderer,
                        ce_weight_power=self.config.ce_weight_power,
                        use_triton=self.use_triton,
                    )
                    columns.append(recon)
                columns.append(self.renderer(energy))
        write_signal_gallery(path, columns, self.dataset)

    def _raw_weights(self) -> dict[str, Any]:
        return {
            "stage": "phase3b",
            "model": to_dict(self.model),
            "energizer": {k: v.detach().cpu().clone() for k, v in self.energizer.state_dict().items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
            "renderer": {k: v.detach().cpu().clone() for k, v in self.renderer.state_dict().items()},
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
        verify_model_match(w, self.model, label="phase3b resume checkpoint")
        self.energizer.load_state_dict(w["energizer"])
        self.surrogates.load_state_dict(w["surrogates"])
        self.resolvers.load_state_dict(w["resolvers"])
        self.restorers.load_state_dict(w["restorers"])
        self.renderer.load_state_dict(w["renderer"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_count = int(state["step_count"])
        self.rng.set_state(state["rng"])


def train(
    root: str | Path,
    *,
    run: str,
    phase2_source: str | Path | None = None,
    phase3a_source: str | Path | None = None,
    from_scratch: bool = False,
    checkpoint_file: str = BEST,
    overrides: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    storage_overrides: dict[str, Any] | None = None,
    upload: bool = True,
    images_path: Path | None = None,
    progress: ProgressFn | None = None,
    device: torch.device | None = None,
) -> RunResult:
    if not from_scratch and (phase2_source is None or phase3a_source is None):
        raise ValueError(
            "phase3b.train requires both phase2_source and phase3a_source unless from_scratch=True is explicitly set"
        )
    if from_scratch and (phase2_source is not None or phase3a_source is not None):
        raise ValueError("phase3b.train with from_scratch=True cannot also receive phase2_source or phase3a_source")

    root = Path(root)
    device = device or default_device()
    model, storage = resolve_configs(model_overrides, storage_overrides)
    config = load(Phase3bConfig, "phase3b", overrides)
    store = make_store(root, storage, upload=upload)
    p2_weights = (
        extract_weights(fetch_checkpoint(store, phase2_source, default_file=checkpoint_file))
        if phase2_source is not None
        else None
    )
    p3a_weights = (
        extract_weights(fetch_checkpoint(store, phase3a_source, default_file=checkpoint_file))
        if phase3a_source is not None
        else None
    )
    dataset = load_dataset(root, model, storage, device, images_path=images_path)
    task = Phase3bTask(
        model,
        config,
        dataset,
        phase2_weights=p2_weights,
        phase3a_weights=p3a_weights,
        from_scratch=from_scratch,
        device=device,
    )
    return run_loop(
        task,
        run=run,
        config={
            "stage": "phase3b",
            "model": to_dict(model),
            "phase3b": to_dict(config),
            "from_scratch": from_scratch,
            "phase2_source": str(phase2_source) if phase2_source else None,
            "phase3a_source": str(phase3a_source) if phase3a_source else None,
        },
        run_config=config.run,
        store=store,
        progress=progress,
    )
