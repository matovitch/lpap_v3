"""Phase 2: additive lifter stack + layout-agnostic LPAP joint training under a frozen image-residual teacher."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.data import ImageSet
from lpap.losses import accuracies, amplitude_weights, probe_ce, signal_l2, surrogate_ce
from lpap.resmlp import tie_orthogonal_init
from lpap.runtime.config import ConfigError, ModelConfig, load, to_dict
from lpap.runtime.optim import learning_rate, make_optimizer
from lpap.runtime.run import ProgressFn, RunConfig, RunResult
from lpap.runtime.run import run as run_loop
from lpap.stages._common import (
    autocast,
    build_geometries,
    build_lifters,
    build_renderer,
    build_resolvers,
    build_restorers,
    build_surrogates,
    build_teacher_from_checkpoint,
    clip_param_groups,
    default_device,
    eval_context,
    evaluate_tier_exact,
    fetch_teacher_checkpoint,
    kept_energy_share,
    load_dataset,
    lossless_pair,
    lossy_pairs,
    lossy_tier_train_forward,
    make_store,
    maybe_compile,
    resolve_configs,
    set_lr,
    slice_exact_code,
    support_entropy,
    verify_model_match,
    write_signal_gallery,
)
from lpap.teacher import Teacher


@dataclass(frozen=True)
class Phase2Config:
    batch_size: int
    learning_rate: float
    warmup_steps: int
    min_lr_ratio: float
    weight_decay: float
    grad_clip: float
    validation_batches: int
    seed: int
    compile: bool
    gallery_samples: int
    run: RunConfig
    ce_weight_power: float | None = None

    def __post_init__(self) -> None:
        if self.ce_weight_power is not None and self.ce_weight_power < 0.0:
            raise ConfigError(f"phase2.ce_weight_power: expected non-negative float, got {self.ce_weight_power!r}")


class Phase2Task:
    """10-pass deterministic stacked supervision of lifters + surrogates + resolvers + restorers + renderer."""

    best_metric = "rec/mean"

    def __init__(
        self,
        model: ModelConfig,
        config: Phase2Config,
        dataset: ImageSet,
        teacher: Teacher,
        *,
        device: torch.device,
    ) -> None:
        if teacher.value_count != model.value_count:
            raise ConfigError(
                f"teacher value_count={teacher.value_count} does not match model value_count={model.value_count}"
            )
        if teacher.rung_count != len(model.pairs):
            raise ConfigError(
                f"teacher rung_count={teacher.rung_count} does not match model pairs count={len(model.pairs)}"
            )
        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device
        self._ce_weight_power = 2.0 if config.ce_weight_power is None else config.ce_weight_power

        self.teacher: Teacher = teacher.to(device).eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

        self.pair_names = tuple(spec.name for spec in model.pairs)
        self.lossy_specs = lossy_pairs(model)
        self.lossless_spec = lossless_pair(model)
        self.geometries = build_geometries(model, device)

        self.lifters = build_lifters(model, device)
        self.surrogates = build_surrogates(model, self.geometries, device)
        self.resolvers = build_resolvers(model, self.geometries, device)
        self.restorers = build_restorers(model, device)
        self.renderer = build_renderer(model, device)
        tie_orthogonal_init(self.lifters.base_lifter, self.renderer, seed=config.seed)

        # Compiled handles for direct calls; uncompiled surrogates/resolvers go to functional_call.
        self._run_lifters = maybe_compile(self.lifters, enabled=config.compile, device=device)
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
            self.lifters,
            self.surrogates,
            self.resolvers,
            self.restorers,
            self.renderer,
        )
        self._clip_groups: dict[str, list[nn.Parameter]] = {
            "rec": [p for m in (self.lifters, self.restorers, self.renderer) for p in m.parameters()],
            "surr": list(self.surrogates.parameters()),
            "res": list(self.resolvers.parameters()),
        }
        self.all_params = [p for m in self.trainable_modules for p in m.parameters()]
        self.optimizer = make_optimizer(
            self.all_params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        self.step_count = 0
        self.rng = torch.Generator(device="cpu").manual_seed(config.seed)

    def compute_batch_loss(self, signals: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run the 10-pass stacked Phase 2 forward and return ``(total_loss, metrics)``."""
        batch_size = signals.shape[0]
        rung_count = len(self.pair_names)
        residuals, targets = self.teacher.residuals_and_targets(signals)

        # Lifters run in fp32 outside autocast so energies and exact LPAP codes are invariant to bf16 rounding.
        prefixes = self._run_lifters(residuals)
        rec_losses: list[torch.Tensor] = []
        surr_ce_total = signals.new_zeros((), dtype=torch.float32)
        res_ce_total = signals.new_zeros((), dtype=torch.float32)
        metrics: dict[str, torch.Tensor] = {}

        for prefix_name, energy in zip(self.pair_names, prefixes, strict=True):
            e_fp32 = energy.detach().float()
            metrics[f"energy_mean/{prefix_name}"] = e_fp32.mean()
            metrics[f"energy_std/{prefix_name}"] = e_fp32.std(unbiased=False)

        with autocast(self.device):
            # Lossy tiers C in {c128, c256, c512}: stack all prefixes C' >= C into one batch.
            for tier_idx, spec in enumerate(self.lossy_specs):
                name = spec.name
                geometry = self.geometries[name]
                active_prefixes = prefixes[tier_idx:]
                active_names = self.pair_names[tier_idx:]
                k_count = len(active_prefixes)
                e_stack = torch.cat(active_prefixes, dim=0)

                out = lossy_tier_train_forward(
                    e_stack,
                    geometry,
                    surrogate=self.surrogates[name],
                    resolver=self.resolvers[name],
                    run_surrogate=self._run_surrogates[name],
                    run_resolver=self._run_resolvers[name],
                    run_restorer=self._run_restorers[name],
                    run_renderer=self._run_renderer,
                )

                # Per-prefix reconstruction MSE (identical to K separate passes).
                target_c = targets[tier_idx]
                tier_mses: list[torch.Tensor] = []
                for k_idx, prefix_name in enumerate(active_names):
                    lo, hi = k_idx * batch_size, (k_idx + 1) * batch_size
                    pair_mse = signal_l2(out.recon[lo:hi], target_c)
                    tier_mses.append(pair_mse)
                    metrics[f"rec_pair/{name}_from_{prefix_name}"] = pair_mse.detach()
                tier_mse = torch.stack(tier_mses).mean()
                rec_losses.append(tier_mse)
                metrics[f"rec/{name}"] = tier_mse.detach()

                # Detached CE losses averaged per prefix (÷K) so denominator matches K separate passes.
                s_ces: list[torch.Tensor] = []
                r_ces: list[torch.Tensor] = []
                for k_idx in range(k_count):
                    lo, hi = k_idx * batch_size, (k_idx + 1) * batch_size
                    sub_code = slice_exact_code(out.code, lo, hi)
                    s_ces.append(surrogate_ce(out.surr_logits_det[lo:hi], sub_code, power=self._ce_weight_power))
                    r_ces.append(probe_ce(out.res_logits_det[lo:hi], sub_code, power=self._ce_weight_power))
                s_ce_tier = torch.stack(s_ces).mean()
                r_ce_tier = torch.stack(r_ces).mean()
                surr_ce_total = surr_ce_total + s_ce_tier
                res_ce_total = res_ce_total + r_ce_tier

                metrics[f"surr_ce/{name}"] = s_ce_tier.detach()
                metrics[f"res_ce/{name}"] = r_ce_tier.detach()

                # Track accuracies & support stats on full-stack prefix e_ll (last chunk).
                ll_lo = (k_count - 1) * batch_size
                ll_code = slice_exact_code(out.code, ll_lo, k_count * batch_size)
                ll_weights = amplitude_weights(ll_code)
                s_acc, s_wacc = accuracies(out.surr_logits_det[ll_lo:], ll_code.local_classes, ll_weights)
                r_acc, r_wacc = accuracies(out.res_logits_det[ll_lo:], ll_code.probes, ll_weights)
                metrics[f"surr_acc/{name}"] = s_acc
                metrics[f"surr_wacc/{name}"] = s_wacc
                metrics[f"res_acc/{name}"] = r_acc
                metrics[f"res_wacc/{name}"] = r_wacc
                metrics[f"kept_share/{name}"] = kept_energy_share(ll_code, prefixes[-1])
                metrics[f"support_entropy/{name}"] = support_entropy(ll_code, self.model.value_count)

            # Lossless tier: renderer(e_ll) vs x.
            x_hat_ll = self._run_renderer(prefixes[-1])
            mse_ll = signal_l2(x_hat_ll, targets[-1])
            rec_losses.append(mse_ll)
            metrics[f"rec/{self.lossless_spec.name}"] = mse_ll.detach()
            metrics[f"rec_pair/{self.lossless_spec.name}_from_{self.lossless_spec.name}"] = mse_ll.detach()

            rec_mean = torch.stack(rec_losses).sum() / rung_count
            total = rec_mean + surr_ce_total + res_ce_total

        metrics["loss/total"] = total.detach()
        metrics["loss/rec"] = rec_mean.detach()
        metrics["loss/surr_ce"] = surr_ce_total.detach()
        metrics["loss/res_ce"] = res_ce_total.detach()
        metrics["rec/mean"] = rec_mean.detach()
        return total, metrics

    def train_step(self) -> Mapping[str, torch.Tensor | float]:
        set_lr(self.optimizer, learning_rate(self.config, self.step_count))
        signals = self.dataset.sample_train(self.config.batch_size, self.rng)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_batch_loss(signals)
        loss.backward()
        if self.config.grad_clip > 0:
            metrics.update(clip_param_groups(self._clip_groups, self.config.grad_clip))
        self.optimizer.step()
        self.step_count += 1
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    @torch.no_grad()
    def validate(self) -> Mapping[str, float]:
        totals: dict[str, float] = {}
        val_batches = self.dataset.validation_batches(self.config.batch_size, self.config.validation_batches)
        batches = max(len(val_batches), 1)

        with eval_context(self.trainable_modules):
            for signals in val_batches:
                residuals, targets = self.teacher.residuals_and_targets(signals)
                prefixes = self.lifters(residuals)
                e_ll = prefixes[-1]
                batch_metrics: dict[str, torch.Tensor] = {}

                for prefix_name, energy in zip(self.pair_names, prefixes, strict=True):
                    e_fp32 = energy.float()
                    batch_metrics[f"energy_mean/{prefix_name}"] = e_fp32.mean()
                    batch_metrics[f"energy_std/{prefix_name}"] = e_fp32.std(unbiased=False)

                with autocast(self.device):
                    tier_rec_means: list[torch.Tensor] = []
                    tier_vs_x: list[torch.Tensor] = []

                    for tier_idx, spec in enumerate(self.lossy_specs):
                        name = spec.name
                        geometry = self.geometries[name]
                        pair_mses: list[torch.Tensor] = []
                        for prefix_idx in range(tier_idx, len(self.pair_names)):
                            prefix_name = self.pair_names[prefix_idx]
                            recon, tier_m = evaluate_tier_exact(
                                prefixes[prefix_idx],
                                targets[tier_idx],
                                geometry,
                                surrogate=self.surrogates[name] if prefix_idx == len(self.pair_names) - 1 else None,
                                resolver=self.resolvers[name],
                                restorer=self.restorers[name],
                                renderer=self.renderer,
                            )
                            pair_mses.append(tier_m["rec"])
                            batch_metrics[f"rec_pair/{name}_from_{prefix_name}"] = tier_m["rec"]
                            if prefix_idx == len(self.pair_names) - 1:
                                vs_x = signal_l2(recon, signals)
                                tier_vs_x.append(vs_x)
                                batch_metrics[f"rec_vs_x/{name}"] = vs_x
                                for key, val in tier_m.items():
                                    if key != "rec":
                                        batch_metrics[f"{key}/{name}"] = val
                        tier_mean = torch.stack(pair_mses).mean()
                        tier_rec_means.append(tier_mean)
                        batch_metrics[f"rec/{name}"] = tier_mean

                    x_hat_ll = self.renderer(e_ll)
                    mse_ll = signal_l2(x_hat_ll, targets[-1])
                    tier_rec_means.append(mse_ll)
                    tier_vs_x.append(mse_ll)
                    batch_metrics[f"rec/{self.lossless_spec.name}"] = mse_ll
                    batch_metrics[f"rec_vs_x/{self.lossless_spec.name}"] = mse_ll
                    batch_metrics["rec/mean"] = torch.stack(tier_rec_means).mean()
                    batch_metrics["rec_vs_x/mean"] = torch.stack(tier_vs_x).mean()

                for key, val in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(val.item()) / batches
        return totals

    @torch.no_grad()
    def gallery(self, path: Path) -> None:
        signals = self.dataset.batch(self.dataset.validation[: self.config.gallery_samples])
        with eval_context(self.trainable_modules):
            residuals, _ = self.teacher.residuals_and_targets(signals)
            e_ll = self.lifters(residuals)[-1]
            with autocast(self.device):
                columns = [signals]
                for spec in self.lossy_specs:
                    name = spec.name
                    recon, _ = evaluate_tier_exact(
                        e_ll,
                        signals,
                        self.geometries[name],
                        surrogate=None,
                        resolver=self.resolvers[name],
                        restorer=self.restorers[name],
                        renderer=self.renderer,
                    )
                    columns.append(recon)
                columns.append(self.renderer(e_ll))
        write_signal_gallery(path, columns)

    def weights(self) -> dict[str, Any]:
        return {
            "stage": "phase2",
            "model": to_dict(self.model),
            "teacher": self.teacher.to_payload(),
            "lifters": {k: v.detach().cpu().clone() for k, v in self.lifters.state_dict().items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
            "renderer": {k: v.detach().cpu().clone() for k, v in self.renderer.state_dict().items()},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self.step_count,
            "rng": self.rng.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        w = state["weights"]
        verify_model_match(w, self.model, label="phase2 resume checkpoint")
        self.lifters.load_state_dict(w["lifters"])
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
    teacher_source: str | Path,
    teacher_file: str | None = None,
    teacher_tiers: Sequence[str] | None = None,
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
    config = load(Phase2Config, "phase2", overrides)
    store = make_store(root, storage, upload=upload)
    teacher_payload = fetch_teacher_checkpoint(store, teacher_source, filename=teacher_file)
    dataset: ImageSet | None = None

    def _ensure_dataset() -> ImageSet:
        nonlocal dataset
        if dataset is None:
            dataset = load_dataset(root, storage, device, images_path=images_path)
        return dataset

    teacher = build_teacher_from_checkpoint(
        teacher_payload,
        model=model,
        device=device,
        label=repr(teacher_source),
        tier_names=teacher_tiers,
        load_batches=lambda: _ensure_dataset().iter_train(2048),
    )
    ds = _ensure_dataset()
    task = Phase2Task(model, config, ds, teacher, device=device)
    run_meta: dict[str, Any] = {
        "stage": "phase2",
        "model": to_dict(model),
        "phase2": to_dict(config),
        "teacher_source": str(teacher_source),
    }
    if teacher_tiers is not None:
        run_meta["teacher_tiers"] = list(teacher_tiers)
    return run_loop(
        task,
        run=run,
        config=run_meta,
        run_config=config.run,
        store=store,
        progress=progress,
    )
