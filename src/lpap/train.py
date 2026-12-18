"""End-to-end LPAP training (ReversibleTransform + SoftLPAP τ + Sudoku-Hybrid Resolvers + Restorers)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from lpap.codec import decoded_energy, frontend, resolver_through
from lpap.data import ImageSet, ensure_images, load_images
from lpap.gallery import grid, signal_tiles, write_png
from lpap.geometry import PairGeometry
from lpap.losses import (
    accuracies,
    dib_entropy_bits,
    energy_eff_dim,
    kept_energy_share,
    probe_ce,
    signal_mse,
    soft_dib_entropy_bits,
    soft_lpap_ce,
    support_entropy,
)
from lpap.lpap import ExactCode, exact_code
from lpap.model import build_modules, extract_model_weights
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, load, load_model, load_storage, to_dict
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.runtime.optim import (
    VALID_SCHEDULES,
    load_optimizer_state,
    lr_scale,
    make_grouped_optimizer,
    set_lr_scale,
)
from lpap.runtime.run import BEST, LAST, ProgressFn, RunConfig, RunResult, load_freshest_checkpoint
from lpap.runtime.run import run as run_loop
from lpap.surrogate import SoftLPAPSurrogate

GROUP_NAMES: tuple[str, ...] = ("transform", "restorer", "surr", "res")


@dataclass(frozen=True)
class LRConfig:
    """Per-module-group peak learning rates."""

    transform: float
    restorer: float
    surr: float
    res: float

    def __post_init__(self) -> None:
        for name in GROUP_NAMES:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ConfigError(f"train.lr.{name}: expected positive finite float, got {value!r}")

    @classmethod
    def uniform(cls, value: float) -> LRConfig:
        return cls(transform=value, restorer=value, surr=value, res=value)

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in GROUP_NAMES}


@dataclass(frozen=True)
class GradClipConfig:
    """Per-group L2 gradient clipping thresholds (``0`` disables clipping for that group)."""

    transform: float
    restorer: float
    surr: float
    res: float

    def __post_init__(self) -> None:
        for name in GROUP_NAMES:
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ConfigError(f"train.grad_clip.{name}: expected non-negative finite float, got {value!r}")

    @classmethod
    def uniform(cls, value: float) -> GradClipConfig:
        return cls(transform=value, restorer=value, surr=value, res=value)

    @property
    def any_enabled(self) -> bool:
        return any(getattr(self, name) > 0.0 for name in GROUP_NAMES)

    def for_group(self, name: str) -> float:
        if name not in GROUP_NAMES:
            raise KeyError(f"unknown grad_clip group {name!r}")
        return float(getattr(self, name))


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    lr: LRConfig
    warmup_steps: int
    min_lr_ratio: float
    schedule: str
    ema_decay: float
    weight_decay: float
    beta2: float
    grad_clip: GradClipConfig
    validation_batches: int
    seed: int
    compile: bool
    gallery_samples: int
    run: RunConfig

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ConfigError(f"train.batch_size: expected positive int, got {self.batch_size!r}")
        if self.warmup_steps < 0:
            raise ConfigError(f"train.warmup_steps: expected non-negative int, got {self.warmup_steps!r}")
        if not math.isfinite(self.min_lr_ratio) or not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ConfigError(f"train.min_lr_ratio: expected float in [0, 1], got {self.min_lr_ratio!r}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ConfigError(f"train.weight_decay: expected non-negative finite float, got {self.weight_decay!r}")
        if not math.isfinite(self.beta2) or not (0.0 < self.beta2 < 1.0):
            raise ConfigError(f"train.beta2: expected float in (0, 1), got {self.beta2!r}")
        if self.validation_batches <= 0:
            raise ConfigError(f"train.validation_batches: expected positive int, got {self.validation_batches!r}")
        if self.gallery_samples <= 0:
            raise ConfigError(f"train.gallery_samples: expected positive int, got {self.gallery_samples!r}")
        if self.schedule not in VALID_SCHEDULES:
            raise ConfigError(f"train.schedule: expected one of {VALID_SCHEDULES}, got {self.schedule!r}")
        if not math.isfinite(self.ema_decay) or not (0.0 <= self.ema_decay < 1.0):
            raise ConfigError(f"train.ema_decay: expected value in [0, 1), got {self.ema_decay!r}")


@dataclass(frozen=True)
class TierTrainOutputs:
    recon: torch.Tensor
    code: ExactCode
    surr_logits: torch.Tensor
    soft_dib_bits: torch.Tensor
    surr_ce: torch.Tensor
    res_logits_det: torch.Tensor
    res_logits_through: torch.Tensor


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _maybe_compile(fn: Any, *, enabled: bool, device: torch.device) -> Any:
    if enabled and device.type == "cuda":
        return torch.compile(fn)
    return fn


@contextlib.contextmanager
def _eval_context(modules: Sequence[nn.Module]) -> Iterator[None]:
    was_training = [m.training for m in modules]
    for m in modules:
        m.eval()
    try:
        yield
    finally:
        for m, prev in zip(modules, was_training, strict=True):
            m.train(prev)


def _grad_l2_norm(params: Sequence[nn.Parameter]) -> torch.Tensor:
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        device = params[0].device if params else torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))


def clip_param_groups(
    groups: Mapping[str, Sequence[nn.Parameter]],
    max_norm: float | Mapping[str, float] | GradClipConfig,
) -> dict[str, torch.Tensor]:
    """Clip each disjoint parameter group independently and return per-group + combined pre-clip L2 norms."""
    metrics: dict[str, torch.Tensor] = {}
    sq_total: torch.Tensor | None = None
    for name, params in groups.items():
        if isinstance(max_norm, GradClipConfig):
            limit = max_norm.for_group(name)
        elif isinstance(max_norm, Mapping):
            limit = float(max_norm[name])
        else:
            limit = float(max_norm)
        if limit > 0.0:
            norm = torch.nn.utils.clip_grad_norm_(params, limit).detach()
        else:
            norm = _grad_l2_norm(params)
        metrics[f"grad_norm/{name}"] = norm
        sq = norm.float().square()
        sq_total = sq if sq_total is None else sq_total + sq
    if sq_total is not None:
        metrics["grad_norm"] = sq_total.sqrt()
    return metrics


def lossy_tier_forward(
    energy: torch.Tensor,
    geometry: PairGeometry,
    *,
    surrogate: SoftLPAPSurrogate,
    resolver: nn.Module,
    run_resolver: nn.Module,
    run_restorer: nn.Module,
    run_inverse: Callable[[torch.Tensor], torch.Tensor],
) -> TierTrainOutputs:
    """One lossy pair's FOUNDATION §2 forward (exact LPAP + SoftLPAP STE) and detached resolver CE head."""
    tokens = geometry.fold(energy)
    code = exact_code(energy, geometry)
    s_logits_ste, s_logits_tau = surrogate.forward_split(tokens)
    soft_h = soft_dib_entropy_bits(s_logits_ste.detach(), geometry.k_max, geometry.probe_count)
    surr_ce = soft_lpap_ce(s_logits_tau, code)
    inputs = frontend(tokens, code, geometry, s_logits_ste)
    p_logits_det = run_resolver(inputs.amplitudes.detach(), inputs.dib_weights.detach())
    p_logits_through = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, p_logits_through, geometry)
    recon = run_inverse(run_restorer(dec_e))
    return TierTrainOutputs(
        recon=recon,
        code=code,
        surr_logits=s_logits_ste.detach(),
        soft_dib_bits=soft_h,
        surr_ce=surr_ce,
        res_logits_det=p_logits_det,
        res_logits_through=p_logits_through,
    )


def verify_model_match(payload: dict[str, Any], model: ModelConfig, *, label: str) -> None:
    """Ensure a checkpoint's embedded ``model`` config and lane hashes match ``ModelConfig``."""
    raw = payload.get("model")
    if raw is None:
        raise ConfigError(f"{label} is missing embedded 'model' config")
    saved = from_dict(ModelConfig, raw)
    if saved != model:
        cur = to_dict(model)
        prev = to_dict(saved)
        diffs = [k for k in cur if cur[k] != prev.get(k)]
        raise ConfigError(f"{label} model config mismatch on {diffs}: checkpoint={prev}, current={cur}")
    saved_hashes = payload.get("lane_hashes")
    if isinstance(saved_hashes, dict):
        expected_hashes = {
            spec.name: PairGeometry(spec, model.value_count).lane_table_hash() for spec in model.lossy_pairs
        }
        if saved_hashes != expected_hashes:
            raise ConfigError(
                f"{label} lane-table hash mismatch (permutation changed across PyTorch versions?): "
                f"checkpoint={saved_hashes}, current={expected_hashes}"
            )


def _fetch_checkpoint(store: ArtifactStore, source: str | Path, default_file: str = BEST) -> dict[str, Any]:
    path = Path(source)
    if path.is_file():
        return checkpoint.load(path)
    loaded = load_freshest_checkpoint(store, str(source), default_file)
    if loaded is None:
        raise FileNotFoundError(f"checkpoint {source!r}/{default_file} not found locally or remotely")
    return loaded[0]


def _extract_weights(payload: dict[str, Any]) -> dict[str, Any]:
    return extract_model_weights(payload, prefer_ema=False)[0]


def _extract_task_field(payload: dict[str, Any], key: str) -> dict[str, Any] | None:
    val = payload.get(key)
    if isinstance(val, dict):
        return val
    task = payload.get("task")
    if isinstance(task, dict) and isinstance(task.get(key), dict):
        return task[key]
    return None


class LPAPTask:
    """End-to-end training: ReversibleTransform + SoftLPAP τ + Sudoku-Hybrid Resolvers + Restorers."""

    best_metric = "rec/mean"

    def __init__(
        self,
        model: ModelConfig,
        config: TrainConfig,
        dataset: ImageSet,
        *,
        init_weights: dict[str, Any] | None = None,
        init_optimizer: dict[str, Any] | None = None,
        init_ema: dict[str, Any] | None = None,
        device: torch.device,
    ) -> None:
        if (init_optimizer is not None or init_ema is not None) and init_weights is None:
            raise ValueError("init_optimizer and init_ema require init_weights")
        if init_weights is not None:
            verify_model_match(init_weights, model, label="init checkpoint")

        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device

        # Seed global RNG so scratch module initializations (including orthogonal mixes) are reproducible.
        torch.manual_seed(config.seed)

        self.lossy_specs = model.lossy_pairs
        self.lossless_spec = model.lossless_pair
        use_compile = config.compile and device.type == "cuda"
        self.modules = build_modules(model, device=device, compile_steps=use_compile)
        self.geometries = self.modules.geometries
        self.transform = self.modules.transform
        self.surrogates = self.modules.surrogates
        self.resolvers = self.modules.resolvers
        self.restorers = self.modules.restorers

        if init_weights is not None:
            self._load_module_weights(init_weights)

        self._run_transform_fwd = _maybe_compile(self.transform.forward, enabled=config.compile, device=device)
        self._run_transform_inv = _maybe_compile(self.transform.inverse, enabled=config.compile, device=device)
        self._run_resolvers = {
            name: _maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.resolvers.items()
        }
        self._run_restorers = {
            name: _maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.restorers.items()
        }

        self._all_modules: tuple[nn.Module, ...] = self.modules.trainable_tuple()
        self._clip_groups: dict[str, list[nn.Parameter]] = self.modules.clip_groups()
        self.all_params: list[nn.Parameter] = self.modules.all_params()
        self.optimizer = make_grouped_optimizer(
            self.modules.named_groups(),
            config.lr.as_dict(),
            weight_decay=config.weight_decay,
            betas=(0.9, config.beta2),
        )
        if init_optimizer is not None:
            load_optimizer_state(
                self.optimizer,
                init_optimizer,
                lrs=config.lr.as_dict(),
                weight_decay=config.weight_decay,
            )

        self._ema_params: list[torch.Tensor] | None = None
        if config.ema_decay > 0.0:
            if init_ema is not None:
                self._ema_params = self._load_ema_params(init_ema)
            else:
                self._ema_params = [p.detach().clone() for p in self.all_params]

        self.step_count = 0
        self.rng = torch.Generator(device="cpu").manual_seed(config.seed)

    def compute_batch_loss(self, signals: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mixes = self.transform.materialize_mixes()
        energy = self._run_transform_fwd(signals, mixes=mixes)
        e_fp32 = energy.detach().float()
        metrics: dict[str, torch.Tensor] = {
            "energy_mean": e_fp32.mean(),
            "energy_std": e_fp32.std(unbiased=False),
            "energy_mu_med": e_fp32.mean(dim=0).abs().median(),
            "energy_eff_dim": energy_eff_dim(e_fp32),
        }

        rec_losses: list[torch.Tensor] = []
        surr_ces: list[torch.Tensor] = []
        res_ces: list[torch.Tensor] = []

        def _inv(e: torch.Tensor) -> torch.Tensor:
            return self._run_transform_inv(e, mixes=mixes)

        with _autocast(self.device):
            for name in self.modules.tier_names:
                geom = self.geometries[name]
                surrogate: SoftLPAPSurrogate = self.surrogates[name]  # type: ignore[assignment]
                out = lossy_tier_forward(
                    energy,
                    geom,
                    surrogate=surrogate,
                    resolver=self.resolvers[name],
                    run_resolver=self._run_resolvers[name],
                    run_restorer=self._run_restorers[name],
                    run_inverse=_inv,
                )
                mse = signal_mse(out.recon, signals)
                r_ce = probe_ce(out.res_logits_det, out.code)
                rec_losses.append(mse)
                surr_ces.append(out.surr_ce)
                res_ces.append(r_ce)

                energy_w = out.code.amplitudes.square()
                s_acc, s_wacc = accuracies(out.surr_logits, out.code.local_classes, energy_w)
                r_acc, r_wacc = accuracies(out.res_logits_det, out.code.probes, energy_w)
                metrics[f"rec/{name}"] = mse.detach()
                metrics[f"dib_bits/{name}"] = dib_entropy_bits(out.code, geom.k_max)
                metrics[f"soft_dib_bits/{name}"] = out.soft_dib_bits.detach()
                metrics[f"surr_ce/{name}"] = out.surr_ce.detach()
                metrics[f"surr_tau/{name}"] = surrogate.tau.detach()
                metrics[f"res_ce/{name}"] = r_ce.detach()
                metrics[f"surr_acc/{name}"] = s_acc
                metrics[f"surr_wacc/{name}"] = s_wacc
                metrics[f"res_acc/{name}"] = r_acc
                metrics[f"res_wacc/{name}"] = r_wacc
                metrics[f"kept_share/{name}"] = kept_energy_share(out.code.amplitudes, energy)
                metrics[f"support_entropy/{name}"] = support_entropy(out.code, self.model.value_count)

            rec_mean = torch.stack(rec_losses).mean()
            res_ce_total = torch.stack(res_ces).sum()
            surr_ce = torch.stack(surr_ces).mean()
            total = rec_mean + res_ce_total + surr_ce

        metrics["loss/total"] = total.detach()
        metrics["loss/rec"] = rec_mean.detach()
        metrics["loss/res_ce"] = res_ce_total.detach()
        metrics["loss/surr_ce"] = surr_ce.detach()
        metrics["rec/mean"] = rec_mean.detach()
        return total, metrics

    def _module_weights(self) -> dict[str, Any]:
        return self.modules.state_weights(self.model)

    def _load_module_weights(self, w: dict[str, Any]) -> None:
        self.modules.load_weights(w)

    def _load_ema_params(self, ema_w: dict[str, Any]) -> list[torch.Tensor]:
        verify_model_match(ema_w, self.model, label="EMA checkpoint")
        backup = [p.detach().clone() for p in self.all_params]
        try:
            self._load_module_weights(ema_w)
            return [p.detach().clone() for p in self.all_params]
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.all_params, backup)

    def _update_ema(self) -> None:
        if self._ema_params is None:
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
        scale = lr_scale(self.config, self.step_count)
        set_lr_scale(self.optimizer, scale)
        signals = self.dataset.sample_train(self.config.batch_size, self.rng)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_batch_loss(signals)
        loss.backward()
        if self.config.grad_clip.any_enabled:
            metrics.update(clip_param_groups(self._clip_groups, self.config.grad_clip))
        self.optimizer.step()
        self._update_ema()
        self.step_count += 1
        out: dict[str, torch.Tensor | float] = dict(metrics)
        out["lr_scale"] = float(scale)
        for name, base_lr in self.config.lr.as_dict().items():
            out[f"lr/{name}"] = float(base_lr * scale)
        return out

    @torch.no_grad()
    def _validate_current(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        val_batches = self.dataset.validation_batches(self.config.batch_size, self.config.validation_batches)
        batches = max(len(val_batches), 1)
        all_energies: list[torch.Tensor] = []

        with _eval_context(self._all_modules):
            mixes = self.transform.materialize_mixes()

            def _inv(e: torch.Tensor) -> torch.Tensor:
                return self.transform.inverse(e, mixes=mixes)

            for signals in val_batches:
                energy = self.transform(signals, mixes=mixes)
                e_fp32 = energy.float()
                all_energies.append(e_fp32)
                batch_metrics: dict[str, torch.Tensor] = {
                    "energy_mean": e_fp32.mean(),
                    "energy_std": e_fp32.std(unbiased=False),
                }
                with _autocast(self.device):
                    tier_recs: list[torch.Tensor] = []
                    tier_ora_recs: list[torch.Tensor] = []
                    for name in self.modules.tier_names:
                        geom = self.geometries[name]
                        tokens = geom.fold(energy)
                        code = exact_code(energy, geom)
                        inputs = frontend(tokens, code, geom, logits=None)
                        p_logits = self.resolvers[name](inputs.amplitudes, inputs.dib_weights)
                        dec_e = decoded_energy(inputs, p_logits, geom)
                        rec = signal_mse(_inv(self.restorers[name](dec_e)), signals)

                        ora_logits = F.one_hot(code.probes, geom.probe_count).float() * 1e3
                        ora_e = decoded_energy(inputs, ora_logits, geom)
                        ora_rec = signal_mse(_inv(self.restorers[name](ora_e)), signals)

                        tier_recs.append(rec)
                        tier_ora_recs.append(ora_rec)

                        energy_w = code.amplitudes.square()
                        res_acc, res_wacc = accuracies(p_logits, code.probes, energy_w)
                        s_logits = self.surrogates[name](tokens)
                        surr_acc, surr_wacc = accuracies(s_logits, code.local_classes, energy_w)
                        dib_bits = dib_entropy_bits(code, geom.k_max)
                        c_eff = geom.spec.bucket_count * (16.0 + dib_bits) / 16.0

                        batch_metrics[f"rec/{name}"] = rec
                        batch_metrics[f"ora_rec/{name}"] = ora_rec
                        batch_metrics[f"gap/{name}"] = rec - ora_rec
                        batch_metrics[f"res_acc/{name}"] = res_acc
                        batch_metrics[f"res_wacc/{name}"] = res_wacc
                        batch_metrics[f"surr_acc/{name}"] = surr_acc
                        batch_metrics[f"surr_wacc/{name}"] = surr_wacc
                        batch_metrics[f"kept_share/{name}"] = kept_energy_share(code.amplitudes, energy)
                        batch_metrics[f"support_entropy/{name}"] = support_entropy(code, self.model.value_count)
                        batch_metrics[f"dib_bits/{name}"] = dib_bits
                        batch_metrics[f"c_eff/{name}"] = c_eff

                    # Conditioning canary (~1e-12 when healthy); excluded from rec/mean.
                    batch_metrics[f"rec/{self.lossless_spec.name}"] = signal_mse(_inv(energy), signals)
                    rec_mean = torch.stack(tier_recs).mean()
                    ora_mean = torch.stack(tier_ora_recs).mean()
                    batch_metrics["rec/mean"] = rec_mean
                    batch_metrics["ora_rec/mean"] = ora_mean
                    batch_metrics["gap/mean"] = rec_mean - ora_mean

                for key, val in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(val.item()) / batches

        if all_energies:
            full_e = torch.cat(all_energies, dim=0)
            totals["energy_mu_med"] = float(full_e.mean(dim=0).abs().median().item())
            totals["energy_eff_dim"] = float(energy_eff_dim(full_e).item())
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
        with self._use_ema_weights(), _eval_context(self._all_modules):
            mixes = self.transform.materialize_mixes()

            def _inv(e: torch.Tensor) -> torch.Tensor:
                return self.transform.inverse(e, mixes=mixes)

            energy = self.transform(signals, mixes=mixes)
            with _autocast(self.device):
                columns = [signals]
                for name in self.modules.tier_names:
                    geom = self.geometries[name]
                    tokens = geom.fold(energy)
                    code = exact_code(energy, geom)
                    inputs = frontend(tokens, code, geom, logits=None)
                    p_logits = self.resolvers[name](inputs.amplitudes, inputs.dib_weights)
                    dec_e = decoded_energy(inputs, p_logits, geom)
                    columns.append(_inv(self.restorers[name](dec_e)))
                columns.append(_inv(energy))
        write_png(path, grid([signal_tiles(col) for col in columns]))

    def weights(self) -> dict[str, Any]:
        """Evaluation weights (EMA weights when ``ema_decay > 0``, else raw weights)."""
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
        verify_model_match(w, self.model, label="resume checkpoint")
        self._load_module_weights(w)
        load_optimizer_state(
            self.optimizer,
            state["optimizer"],
            lrs=self.config.lr.as_dict(),
            weight_decay=self.config.weight_decay,
        )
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
    run: str | None = None,
    source: str | Path | None = None,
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
    """Train LPAP end-to-end from scratch (default) or initialized from ``source``."""
    if load_optimizer and source is None:
        raise ValueError("load_optimizer=True requires source")

    root = Path(root)
    device = device or default_device()
    model = load_model(model_overrides)
    storage = load_storage(storage_overrides)
    config = load(TrainConfig, "train", overrides)
    run = config.run.name if run is None else run
    store = ArtifactStore(root, storage.artifacts_repo if upload else None, token=load_hf_token() if upload else None)

    init_weights = None
    init_optimizer = None
    init_ema = None
    if source is not None:
        default_ckpt = checkpoint_file if checkpoint_file is not None else (LAST if load_optimizer else BEST)
        payload = _fetch_checkpoint(store, source, default_file=default_ckpt)
        init_weights = _extract_weights(payload)
        if load_optimizer:
            init_optimizer = _extract_task_field(payload, "optimizer")
            if init_optimizer is None:
                raise ValueError(
                    f"load_optimizer=True requested, but checkpoint {source!r}/{default_ckpt} has no optimizer state"
                )
            init_ema = _extract_task_field(payload, "ema")

    path = images_path or ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)
    dataset = ImageSet(load_images(path), device)
    task = LPAPTask(
        model,
        config,
        dataset,
        init_weights=init_weights,
        init_optimizer=init_optimizer,
        init_ema=init_ema,
        device=device,
    )
    return run_loop(
        task,
        run=run,
        config={
            "model": to_dict(model),
            "train": to_dict(config),
            "source": str(source) if source else None,
            "load_optimizer": load_optimizer,
        },
        run_config=config.run,
        store=store,
        progress=progress,
    )
