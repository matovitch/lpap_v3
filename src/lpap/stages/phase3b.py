"""Phase 3b: raw end-to-end joint fine-tuning (energizer + surrogates + resolvers + restorers + renderer)."""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.data import ImageSet
from lpap.losses import accuracies, amplitude_weights, probe_ce, signal_l2, surrogate_ce
from lpap.resmlp import tie_orthogonal_init
from lpap.runtime.config import ConfigError, ModelConfig, load, to_dict
from lpap.runtime.optim import VALID_SCHEDULES, learning_rate, make_optimizer
from lpap.runtime.run import BEST, LAST, ProgressFn, RunConfig, RunResult
from lpap.runtime.run import run as run_loop
from lpap.stages._common import (
    autocast,
    build_energizer,
    build_geometries,
    build_renderer,
    build_resolvers,
    build_restorers,
    build_surrogates,
    clip_param_groups,
    default_device,
    eval_context,
    evaluate_tier_exact,
    extract_ema,
    extract_optimizer,
    extract_weights,
    fetch_checkpoint,
    kept_energy_share,
    load_dataset,
    lossless_pair,
    lossy_pairs,
    lossy_tier_train_forward,
    make_store,
    maybe_compile,
    resolve_configs,
    set_lr,
    support_entropy,
    verify_model_match,
    write_signal_gallery,
)


@dataclass(frozen=True)
class Phase3bConfig:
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
    enc_res_ce_weight: float = 0.0
    schedule: str | None = None
    ema_decay: float | None = None
    ce_weight_power: float | None = None

    def __post_init__(self) -> None:
        if self.enc_res_ce_weight < 0.0:
            raise ConfigError(f"phase3b.enc_res_ce_weight: expected non-negative float, got {self.enc_res_ce_weight!r}")
        if self.enc_res_ce_weight > 0.02:
            warnings.warn(
                f"phase3b.enc_res_ce_weight={self.enc_res_ce_weight!r} is large (> 0.02): "
                "Resolver CE gradients into the Energizer are ~10-20x larger than rec_mean and may collapse "
                "probe diversity (ce_loss_weight was removed; enc_res_ce_weight is not a detached CE scaler).",
                UserWarning,
                stacklevel=2,
            )
        if self.schedule is not None and self.schedule not in VALID_SCHEDULES:
            raise ConfigError(f"phase3b.schedule: expected one of {VALID_SCHEDULES}, got {self.schedule!r}")
        if self.ema_decay is not None and not (0.0 < self.ema_decay < 1.0):
            raise ConfigError(f"phase3b.ema_decay: expected value in (0, 1), got {self.ema_decay!r}")
        if self.ce_weight_power is not None and self.ce_weight_power < 0.0:
            raise ConfigError(f"phase3b.ce_weight_power: expected non-negative float, got {self.ce_weight_power!r}")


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
        phase3b_weights: dict[str, Any] | None = None,
        phase3b_optimizer: dict[str, Any] | None = None,
        phase3b_ema: dict[str, Any] | None = None,
        from_scratch: bool = False,
        device: torch.device,
    ) -> None:
        has_p2_p3a = phase2_weights is not None or phase3a_weights is not None
        has_p3b = phase3b_weights is not None
        modes = int(from_scratch) + int(has_p3b) + int(has_p2_p3a)
        if modes != 1:
            raise ValueError(
                "Phase3bTask requires exactly one initialization mode: "
                "(phase2_weights + phase3a_weights), phase3b_weights, or from_scratch=True"
            )
        if has_p2_p3a and (phase2_weights is None or phase3a_weights is None):
            raise ValueError(
                "Phase3bTask requires both phase2_weights and phase3a_weights unless phase3b_weights or from_scratch=True is set"
            )
        if (phase3b_optimizer is not None or phase3b_ema is not None) and phase3b_weights is None:
            raise ValueError("phase3b_optimizer and phase3b_ema require phase3b_weights")
        if phase2_weights is not None:
            verify_model_match(phase2_weights, model, label="phase2 checkpoint")
        if phase3a_weights is not None:
            verify_model_match(phase3a_weights, model, label="phase3a checkpoint")
        if phase3b_weights is not None:
            verify_model_match(phase3b_weights, model, label="phase3b checkpoint")

        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device
        self._ce_weight_power = 2.0 if config.ce_weight_power is None else config.ce_weight_power

        self.lossy_specs = lossy_pairs(model)
        self.lossless_spec = lossless_pair(model)
        self.geometries = build_geometries(model, device)

        self.energizer = build_energizer(model, device)
        self.surrogates = build_surrogates(model, self.geometries, device)
        self.resolvers = build_resolvers(model, self.geometries, device)
        self.restorers = build_restorers(model, device)
        self.renderer = build_renderer(model, device)

        if phase3b_weights is not None:
            self._load_module_weights(phase3b_weights)
        elif from_scratch:
            tie_orthogonal_init(self.energizer, self.renderer, seed=config.seed)
        else:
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
        self._clip_groups: dict[str, list[nn.Parameter]] = {
            "rec": [p for m in (self.energizer, self.restorers, self.renderer) for p in m.parameters()],
            "surr": list(self.surrogates.parameters()),
            "res": list(self.resolvers.parameters()),
        }
        self.all_params = [p for m in self.trainable_modules for p in m.parameters()]
        self.optimizer = make_optimizer(
            self.all_params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        if phase3b_optimizer is not None:
            self.optimizer.load_state_dict(phase3b_optimizer)
            for group in self.optimizer.param_groups:
                group["lr"] = config.learning_rate
                group["weight_decay"] = config.weight_decay

        self._ema_params: list[torch.Tensor] | None = None
        if config.ema_decay is not None:
            if phase3b_ema is not None:
                self._ema_params = self._load_ema_params(phase3b_ema)
            else:
                self._ema_params = [p.detach().clone() for p in self.all_params]

        self.step_count = 0
        self.rng = torch.Generator(device="cpu").manual_seed(config.seed)

    def compute_batch_loss(self, signals: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rung_count = len(self.model.pairs)
        # Energizer runs in fp32 outside autocast so energies and exact LPAP codes are invariant to bf16 rounding.
        energy = self._run_energizer(signals)
        e_fp32 = energy.detach().float()
        metrics: dict[str, torch.Tensor] = {
            "energy_mean": e_fp32.mean(),
            "energy_std": e_fp32.std(unbiased=False),
        }

        rec_losses: list[torch.Tensor] = []
        enc_res_ces: list[torch.Tensor] = []
        surr_ce_total = signals.new_zeros((), dtype=torch.float32)
        res_ce_total = signals.new_zeros((), dtype=torch.float32)

        with autocast(self.device):
            for spec in self.lossy_specs:
                name = spec.name
                geometry = self.geometries[name]
                out = lossy_tier_train_forward(
                    energy,
                    geometry,
                    surrogate=self.surrogates[name],
                    resolver=self.resolvers[name],
                    run_surrogate=self._run_surrogates[name],
                    run_resolver=self._run_resolvers[name],
                    run_restorer=self._run_restorers[name],
                    run_renderer=self._run_renderer,
                )

                mse = signal_l2(out.recon, signals)
                rec_losses.append(mse)
                metrics[f"rec/{name}"] = mse.detach()

                s_ce = surrogate_ce(out.surr_logits_det, out.code, power=self._ce_weight_power)
                r_ce = probe_ce(out.res_logits_det, out.code, power=self._ce_weight_power)
                surr_ce_total = surr_ce_total + s_ce
                res_ce_total = res_ce_total + r_ce
                if self.config.enc_res_ce_weight > 0.0:
                    enc_res_ces.append(probe_ce(out.res_logits_through, out.code, power=self._ce_weight_power))

                weights = amplitude_weights(out.code)
                s_acc, s_wacc = accuracies(out.surr_logits_det, out.code.local_classes, weights)
                r_acc, r_wacc = accuracies(out.res_logits_det, out.code.probes, weights)
                metrics[f"surr_ce/{name}"] = s_ce.detach()
                metrics[f"res_ce/{name}"] = r_ce.detach()
                metrics[f"surr_acc/{name}"] = s_acc
                metrics[f"surr_wacc/{name}"] = s_wacc
                metrics[f"res_acc/{name}"] = r_acc
                metrics[f"res_wacc/{name}"] = r_wacc
                metrics[f"kept_share/{name}"] = kept_energy_share(out.code, energy)
                metrics[f"support_entropy/{name}"] = support_entropy(out.code, self.model.value_count)

            x_hat_ll = self._run_renderer(energy)
            mse_ll = signal_l2(x_hat_ll, signals)
            rec_losses.append(mse_ll)
            metrics[f"rec/{self.lossless_spec.name}"] = mse_ll.detach()

            rec_mean = torch.stack(rec_losses).sum() / rung_count
            total = rec_mean + surr_ce_total + res_ce_total
            if enc_res_ces:
                enc_res_ce = torch.stack(enc_res_ces).mean()
                enc_res_ce_weighted = self.config.enc_res_ce_weight * enc_res_ce
                total = total + enc_res_ce_weighted
                enc_ce_w_det = enc_res_ce_weighted.detach()
                metrics["loss/enc_res_ce"] = enc_res_ce.detach()
                metrics["loss/enc_res_ce_weighted"] = enc_ce_w_det
                metrics["loss/enc_res_ce_share"] = enc_ce_w_det / (rec_mean.detach() + enc_ce_w_det).clamp_min(1e-12)

        metrics["loss/total"] = total.detach()
        metrics["loss/rec"] = rec_mean.detach()
        metrics["loss/surr_ce"] = surr_ce_total.detach()
        metrics["loss/res_ce"] = res_ce_total.detach()
        metrics["rec/mean"] = rec_mean.detach()
        return total, metrics

    def _module_weights(self) -> dict[str, Any]:
        return {
            "stage": "phase3b",
            "model": to_dict(self.model),
            "energizer": {k: v.detach().cpu().clone() for k, v in self.energizer.state_dict().items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
            "renderer": {k: v.detach().cpu().clone() for k, v in self.renderer.state_dict().items()},
        }

    def _load_module_weights(self, w: dict[str, Any]) -> None:
        self.energizer.load_state_dict(w["energizer"])
        self.surrogates.load_state_dict(w["surrogates"])
        self.resolvers.load_state_dict(w["resolvers"])
        self.restorers.load_state_dict(w["restorers"])
        self.renderer.load_state_dict(w["renderer"])

    def _load_ema_params(self, ema_w: dict[str, Any]) -> list[torch.Tensor]:
        verify_model_match(ema_w, self.model, label="phase3b EMA checkpoint")
        backup = [p.detach().clone() for p in self.all_params]
        try:
            self._load_module_weights(ema_w)
            return [p.detach().clone() for p in self.all_params]
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.all_params, backup)

    def _update_ema(self) -> None:
        if self._ema_params is None or self.config.ema_decay is None:
            return
        with torch.no_grad():
            torch._foreach_lerp_(self._ema_params, [p.detach() for p in self.all_params], 1.0 - self.config.ema_decay)

    @contextlib.contextmanager
    def _use_ema_weights(self) -> Iterator[None]:
        if self._ema_params is None:
            yield
            return
        backup = [p.detach().clone() for p in self.all_params]
        with torch.no_grad():
            torch._foreach_copy_(self.all_params, self._ema_params)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.all_params, backup)

    def train_step(self) -> Mapping[str, torch.Tensor | float]:
        set_lr(self.optimizer, learning_rate(self.config, self.step_count))
        signals = self.dataset.sample_train(self.config.batch_size, self.rng)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_batch_loss(signals)
        loss.backward()
        if self.config.grad_clip > 0:
            metrics.update(clip_param_groups(self._clip_groups, self.config.grad_clip))
        self.optimizer.step()
        self._update_ema()
        self.step_count += 1
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    @torch.no_grad()
    def _validate_current(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        val_batches = self.dataset.validation_batches(self.config.batch_size, self.config.validation_batches)
        batches = max(len(val_batches), 1)

        with eval_context(self.trainable_modules):
            for signals in val_batches:
                energy = self.energizer(signals)
                e_fp32 = energy.float()
                batch_metrics: dict[str, torch.Tensor] = {
                    "energy_mean": e_fp32.mean(),
                    "energy_std": e_fp32.std(unbiased=False),
                }
                with autocast(self.device):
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
    def validate(self) -> Mapping[str, float]:
        if self._ema_params is None:
            return self._validate_current()
        raw_metrics = self._validate_current()
        with self._use_ema_weights():
            ema_metrics = self._validate_current()
        ema_metrics["raw/rec/mean"] = raw_metrics["rec/mean"]
        return ema_metrics

    @torch.no_grad()
    def gallery(self, path: Path) -> None:
        signals = self.dataset.batch(self.dataset.validation[: self.config.gallery_samples])
        with self._use_ema_weights(), eval_context(self.trainable_modules):
            energy = self.energizer(signals)
            with autocast(self.device):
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
                    )
                    columns.append(recon)
                columns.append(self.renderer(energy))
        write_signal_gallery(path, columns)

    def weights(self) -> dict[str, Any]:
        """Evaluation weights (EMA weights when ``ema_decay`` is set, else raw weights)."""
        with self._use_ema_weights():
            return self._module_weights()

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "weights": self._module_weights(),
            "optimizer": self.optimizer.state_dict(),
            "step_count": self.step_count,
            "rng": self.rng.get_state(),
        }
        if self._ema_params is not None:
            state["ema"] = self.weights()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        w = state["weights"]
        verify_model_match(w, self.model, label="phase3b resume checkpoint")
        self._load_module_weights(w)
        self.optimizer.load_state_dict(state["optimizer"])
        for group in self.optimizer.param_groups:
            group["weight_decay"] = self.config.weight_decay
        if self._ema_params is not None:
            ema_state = state.get("ema")
            if ema_state is not None:
                self._ema_params = self._load_ema_params(ema_state)
            else:
                self._ema_params = [p.detach().clone() for p in self.all_params]
        self.step_count = int(state["step_count"])
        self.rng.set_state(state["rng"])


def train(
    root: str | Path,
    *,
    run: str,
    phase2_source: str | Path | None = None,
    phase3a_source: str | Path | None = None,
    phase3b_source: str | Path | None = None,
    from_scratch: bool = False,
    load_optimizer: bool = False,
    checkpoint_file: str | None = None,
    overrides: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    storage_overrides: dict[str, Any] | None = None,
    upload: bool = True,
    images_path: Path | None = None,
    progress: ProgressFn | None = None,
    device: torch.device | None = None,
) -> RunResult:
    has_p2_p3a = phase2_source is not None or phase3a_source is not None
    has_p3b = phase3b_source is not None
    modes = int(from_scratch) + int(has_p3b) + int(has_p2_p3a)
    if modes != 1:
        raise ValueError(
            "phase3b.train requires exactly one initialization mode: "
            "(phase2_source + phase3a_source), phase3b_source, or from_scratch=True"
        )
    if has_p2_p3a and (phase2_source is None or phase3a_source is None):
        raise ValueError(
            "phase3b.train requires both phase2_source and phase3a_source unless phase3b_source or from_scratch=True is set"
        )
    if load_optimizer and not has_p3b:
        raise ValueError("load_optimizer=True requires phase3b_source")

    default_ckpt = checkpoint_file if checkpoint_file is not None else (LAST if load_optimizer else BEST)
    root = Path(root)
    device = device or default_device()
    model, storage = resolve_configs(model_overrides, storage_overrides)
    config = load(Phase3bConfig, "phase3b", overrides)
    store = make_store(root, storage, upload=upload)
    p2_weights = (
        extract_weights(fetch_checkpoint(store, phase2_source, default_file=default_ckpt))
        if phase2_source is not None
        else None
    )
    p3a_weights = (
        extract_weights(fetch_checkpoint(store, phase3a_source, default_file=default_ckpt))
        if phase3a_source is not None
        else None
    )
    p3b_weights = None
    p3b_optimizer = None
    p3b_ema = None
    if phase3b_source is not None:
        p3b_payload = fetch_checkpoint(store, phase3b_source, default_file=default_ckpt)
        p3b_weights = extract_weights(p3b_payload)
        if load_optimizer:
            p3b_optimizer = extract_optimizer(p3b_payload)
            if p3b_optimizer is None:
                raise ValueError(
                    f"load_optimizer=True requested, but checkpoint {phase3b_source!r}/{default_ckpt} has no optimizer state"
                )
            p3b_ema = extract_ema(p3b_payload)
    dataset = load_dataset(root, storage, device, images_path=images_path)
    task = Phase3bTask(
        model,
        config,
        dataset,
        phase2_weights=p2_weights,
        phase3a_weights=p3a_weights,
        phase3b_weights=p3b_weights,
        phase3b_optimizer=p3b_optimizer,
        phase3b_ema=p3b_ema,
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
            "load_optimizer": load_optimizer,
            "phase2_source": str(phase2_source) if phase2_source else None,
            "phase3a_source": str(phase3a_source) if phase3a_source else None,
            "phase3b_source": str(phase3b_source) if phase3b_source else None,
        },
        run_config=config.run,
        store=store,
        progress=progress,
    )
