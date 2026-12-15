"""End-to-end LPAP training (reversible transform + SoftLPAP τ + resolvers + restorers)."""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.codec import decoded_energy, frontend, resolver_through
from lpap.data import ImageSet, ensure_images, load_images
from lpap.gallery import grid, signal_tiles, write_png
from lpap.geometry import PairGeometry
from lpap.losses import (
    accuracies,
    dib_entropy_bits,
    normalized_entropy,
    signal_mse,
    soft_dib_entropy_bits,
    soft_lpap_ce,
)
from lpap.lpap import ExactCode, exact_code
from lpap.model import build_modules, extract_model_weights
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, load, load_model, load_storage, to_dict
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.runtime.optim import (
    VALID_SCHEDULES,
    learning_rate,
    load_optimizer_state,
    make_grouped_optimizer,
)
from lpap.runtime.run import BEST, LAST, ProgressFn, RunConfig, RunResult, load_freshest_checkpoint
from lpap.runtime.run import run as run_loop
from lpap.surrogate import SoftLPAPSurrogate


@dataclass(frozen=True)
class GradClipConfig:
    """Per-group L2 gradient clipping thresholds (``0`` disables clipping for that group)."""

    transform: float
    restorer: float
    surr: float
    res: float

    def __post_init__(self) -> None:
        for name in ("transform", "restorer", "surr", "res"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ConfigError(f"train.grad_clip.{name}: expected non-negative finite float, got {value!r}")

    @classmethod
    def uniform(cls, value: float) -> GradClipConfig:
        return cls(transform=value, restorer=value, surr=value, res=value)

    @property
    def any_enabled(self) -> bool:
        return self.transform > 0.0 or self.restorer > 0.0 or self.surr > 0.0 or self.res > 0.0

    def for_group(self, name: str) -> float:
        if name not in ("transform", "restorer", "surr", "res"):
            raise KeyError(f"unknown grad_clip group {name!r}")
        return float(getattr(self, name))


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    learning_rate: float
    warmup_steps: int
    min_lr_ratio: float
    schedule: str
    ema_decay: float
    weight_decay: float
    beta2: float
    grad_clip: GradClipConfig
    enc_res_ce_weight: float
    validation_batches: int
    seed: int
    compile: bool
    gallery_samples: int
    run: RunConfig
    freeze_transform: bool = False

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ConfigError(f"train.batch_size: expected positive int, got {self.batch_size!r}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ConfigError(f"train.learning_rate: expected positive finite float, got {self.learning_rate!r}")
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
        if not math.isfinite(self.enc_res_ce_weight) or self.enc_res_ce_weight < 0.0:
            raise ConfigError(f"train.enc_res_ce_weight: expected non-negative float, got {self.enc_res_ce_weight!r}")
        if self.enc_res_ce_weight > 0.02:
            warnings.warn(
                f"train.enc_res_ce_weight={self.enc_res_ce_weight!r} is large (> 0.02): "
                "Resolver CE gradients into the Transform are ~10-20x larger than rec_mean and may collapse "
                "probe diversity.",
                UserWarning,
                stacklevel=2,
            )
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
    """Clip each disjoint parameter group independently and return per-group + combined pre-clip L2 norms.

    ``max_norm`` may be a uniform float, a mapping keyed by group name, or a :class:`GradClipConfig`.
    A threshold of ``0`` leaves that group's gradients unclipped while still reporting its L2 norm.
    """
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
    # Single SoftLPAP forward with exact gradient isolation:
    # s_logits_ste -> tokens only (scaled by grad_scale); s_logits_tau -> log_tau only (unscaled).
    s_logits_ste, s_logits_tau = surrogate.forward_split(tokens)
    soft_h = soft_dib_entropy_bits(s_logits_ste.detach(), geometry.k_max, geometry.probe_count)
    surr_ce = soft_lpap_ce(s_logits_tau, code)
    inputs = frontend(tokens, code, geometry, s_logits_ste)
    p_logits_through = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, p_logits_through, geometry)
    recon = run_inverse(run_restorer(dec_e))
    p_logits_det = run_resolver(inputs.amplitudes.detach(), inputs.dib_weights.detach())
    return TierTrainOutputs(
        recon=recon,
        code=code,
        surr_logits=s_logits_ste.detach(),
        soft_dib_bits=soft_h,
        surr_ce=surr_ce,
        res_logits_det=p_logits_det,
        res_logits_through=p_logits_through,
    )


def _kept_energy_share(code: ExactCode, energy: torch.Tensor) -> torch.Tensor:
    kept = code.amplitudes.detach().float().square().sum(dim=-1)
    total = energy.detach().float().square().sum(dim=-1).clamp_min(1e-12)
    return (kept / total).mean()


def _support_entropy(code: ExactCode, value_count: int) -> torch.Tensor:
    counts = torch.bincount(code.sources.detach().flatten(), minlength=value_count)
    return normalized_entropy(counts)


@torch.no_grad()
def evaluate_tier_exact(
    energy: torch.Tensor,
    target: torch.Tensor,
    geometry: PairGeometry,
    *,
    surrogate: nn.Module | None,
    resolver: nn.Module,
    restorer: nn.Module,
    inverse: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run exact LPAP forward for one lossy pair and return ``(reconstruction, metrics)``."""
    tokens = geometry.fold(energy)
    code = exact_code(energy, geometry)
    inputs = frontend(tokens, code, geometry, logits=None)
    p_logits = resolver(inputs.amplitudes, inputs.dib_weights)
    dec_e = decoded_energy(inputs, p_logits, geometry)
    recon = inverse(restorer(dec_e))

    energy_w = code.amplitudes.square()
    res_acc, res_wacc = accuracies(p_logits, code.probes, energy_w)
    dib_bits = dib_entropy_bits(code, geometry.spec.k_max)
    c_eff = geometry.spec.bucket_count * (16.0 + dib_bits) / 16.0
    metrics: dict[str, torch.Tensor] = {
        "rec": signal_mse(recon, target),
        "res_acc": res_acc,
        "res_wacc": res_wacc,
        "kept_share": _kept_energy_share(code, energy),
        "support_entropy": _support_entropy(code, geometry.value_count),
        "dib_bits": dib_bits,
        "c_eff": c_eff,
    }
    if surrogate is not None:
        s_logits = surrogate(tokens)
        surr_acc, surr_wacc = accuracies(s_logits, code.local_classes, energy_w)
        metrics["surr_acc"] = surr_acc
        metrics["surr_wacc"] = surr_wacc
    return recon, metrics


def verify_model_match(payload: dict[str, Any], model: ModelConfig, *, label: str) -> None:
    """Ensure a checkpoint's embedded ``model`` config (and optional lane hashes) match ``ModelConfig``."""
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
    if model.bottleneck == "lpap" and isinstance(saved_hashes, dict):
        expected_hashes = {
            spec.name: PairGeometry(spec, model.value_count).lane_table_hash() for spec in model.lossy_pairs
        }
        if saved_hashes != expected_hashes:
            raise ConfigError(
                f"{label} lane-table hash mismatch (permutation changed across PyTorch versions?): "
                f"checkpoint={saved_hashes}, current={expected_hashes}"
            )


def verify_transform_match(payload: dict[str, Any], model: ModelConfig, *, label: str) -> None:
    """Ensure a source checkpoint's ``ReversibleTransform`` geometry matches ``model`` (cross-bottleneck transfer)."""
    raw = payload.get("model")
    if raw is None:
        raise ConfigError(f"{label} is missing embedded 'model' config")
    saved = from_dict(ModelConfig, raw)
    fields = ("value_count", "transform_blocks", "resmlp_d_ff")
    diffs = [f for f in fields if getattr(saved, f) != getattr(model, f)]
    if diffs:
        raise ConfigError(
            f"{label} transform config mismatch on {diffs}: "
            f"checkpoint={ {f: getattr(saved, f) for f in fields} }, "
            f"current={ {f: getattr(model, f) for f in fields} }"
        )
    if not isinstance(payload.get("transform"), dict):
        raise ConfigError(f"{label} is missing 'transform' weights")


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
    """End-to-end training: reversible transform + SoftLPAP τ + resolvers + restorers."""

    best_metric = "rec/mean"

    def __init__(
        self,
        model: ModelConfig,
        config: TrainConfig,
        dataset: ImageSet,
        *,
        init_weights: dict[str, Any] | None = None,
        init_transform_weights: dict[str, Any] | None = None,
        init_optimizer: dict[str, Any] | None = None,
        init_ema: dict[str, Any] | None = None,
        device: torch.device,
    ) -> None:
        if init_weights is not None and init_transform_weights is not None:
            raise ConfigError("init_weights and init_transform_weights are mutually exclusive")
        if (init_optimizer is not None or init_ema is not None) and init_weights is None:
            raise ValueError("init_optimizer and init_ema require init_weights")
        if init_weights is not None:
            verify_model_match(init_weights, model, label="init checkpoint")
        if init_transform_weights is not None:
            verify_transform_match(init_transform_weights, model, label="init_transform_from checkpoint")

        self.model = model
        self.config = config
        self.dataset = dataset
        self.device = device

        # Seed global RNG so scratch module initializations (including orthogonal mixes) are reproducible.
        torch.manual_seed(config.seed)

        self.lossy_specs = model.lossy_pairs
        self.lossless_spec = model.lossless_pair
        use_compile = config.compile and device.type == "cuda"
        self.modules = build_modules(model, device=device, compile_surrogate_step=use_compile)
        self.bottleneck = self.modules.bottleneck
        self.geometries = self.modules.geometries
        self.transform = self.modules.transform
        self.surrogates = self.modules.surrogates
        self.resolvers = self.modules.resolvers
        self.restorers = self.modules.restorers

        if init_weights is not None:
            self._load_module_weights(init_weights)
        elif init_transform_weights is not None:
            self.transform.load_state_dict(init_transform_weights["transform"])

        if config.freeze_transform:
            self.transform.requires_grad_(False)
            self.transform.eval()

        self._run_transform_fwd = _maybe_compile(self.transform.forward, enabled=config.compile, device=device)
        self._run_transform_inv = _maybe_compile(self.transform.inverse, enabled=config.compile, device=device)
        self.bottleneck.compile(enabled=config.compile, device=device)
        self._run_restorers = {
            name: _maybe_compile(mod, enabled=config.compile, device=device) for name, mod in self.restorers.items()
        }

        self._all_modules: tuple[nn.Module, ...] = self.modules.trainable_tuple()
        self.trainable_modules: tuple[nn.Module, ...] = (
            tuple(m for m in self._all_modules if m is not self.transform)
            if config.freeze_transform
            else self._all_modules
        )
        self._clip_groups: dict[str, list[nn.Parameter]] = {
            **({} if config.freeze_transform else {"transform": list(self.transform.parameters())}),
            "restorer": list(self.restorers.parameters()),
            **self.bottleneck.clip_groups(),
        }
        self.all_params = [p for m in self.trainable_modules for p in m.parameters() if p.requires_grad]
        self.optimizer = make_grouped_optimizer(
            self.trainable_modules,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, config.beta2),
        )
        if init_optimizer is not None:
            load_optimizer_state(
                self.optimizer,
                init_optimizer,
                legacy_param_order=self.all_params,
                lr=config.learning_rate,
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
        # Materialize orthogonal mix matrices once in fp32 and reuse across forward + all lossy inverse calls.
        if self.config.freeze_transform:
            with torch.no_grad():
                mixes = self.transform.materialize_mixes()
                energy = self._run_transform_fwd(signals, mixes=mixes)
        else:
            mixes = self.transform.materialize_mixes()
            energy = self._run_transform_fwd(signals, mixes=mixes)
        e_fp32 = energy.detach().float()
        metrics: dict[str, torch.Tensor] = {
            "energy_mean": e_fp32.mean(),
            "energy_std": e_fp32.std(unbiased=False),
        }

        rec_losses: list[torch.Tensor] = []
        surr_ces: list[torch.Tensor] = []
        res_ces: list[torch.Tensor] = []
        enc_res_ces: list[torch.Tensor] = []

        def _inv(e: torch.Tensor) -> torch.Tensor:
            return self._run_transform_inv(e, mixes=mixes)

        with _autocast(self.device):
            for name in self.bottleneck.tier_names:
                out = self.bottleneck.train_tier(
                    name,
                    energy,
                    enc_res_ce_weight=self.config.enc_res_ce_weight,
                )
                recon = _inv(self._run_restorers[name](out.decoded_energy))

                mse = signal_mse(recon, signals)
                rec_losses.append(mse)
                metrics[f"rec/{name}"] = mse.detach()
                for key, val in out.metrics.items():
                    metrics[f"{key}/{name}"] = val
                if out.surr_ce is not None:
                    surr_ces.append(out.surr_ce)
                if out.res_ce is not None:
                    res_ces.append(out.res_ce)
                if out.enc_res_ce is not None:
                    enc_res_ces.append(out.enc_res_ce)

            # Lossless round-trip T^-1(T(x)) == x identically: omit mse_ll from total loss.
            rec_mean = torch.stack(rec_losses).mean()
            total = rec_mean
            if res_ces:
                res_ce_total = torch.stack(res_ces).sum()
                total = total + res_ce_total
                metrics["loss/res_ce"] = res_ce_total.detach()
            if surr_ces:
                surr_ce = torch.stack(surr_ces).mean()
                total = total + surr_ce
                metrics["loss/surr_ce"] = surr_ce.detach()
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
        lr = learning_rate(self.config, self.step_count)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        signals = self.dataset.sample_train(self.config.batch_size, self.rng)
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.compute_batch_loss(signals)
        loss.backward()
        if self.config.grad_clip.any_enabled:
            metrics.update(clip_param_groups(self._clip_groups, self.config.grad_clip))
        self.optimizer.step()
        self._update_ema()
        self.step_count += 1
        metrics["lr"] = float(lr)
        return metrics

    @torch.no_grad()
    def _validate_current(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        val_batches = self.dataset.validation_batches(self.config.batch_size, self.config.validation_batches)
        batches = max(len(val_batches), 1)

        with _eval_context(self._all_modules):
            mixes = self.transform.materialize_mixes()

            def _inv(e: torch.Tensor) -> torch.Tensor:
                return self.transform.inverse(e, mixes=mixes)

            for signals in val_batches:
                energy = self.transform(signals, mixes=mixes)
                e_fp32 = energy.float()
                batch_metrics: dict[str, torch.Tensor] = {
                    "energy_mean": e_fp32.mean(),
                    "energy_std": e_fp32.std(unbiased=False),
                }
                with _autocast(self.device):
                    tier_recs: list[torch.Tensor] = []
                    for name in self.bottleneck.tier_names:
                        dec_e, tier_m = self.bottleneck.eval_tier(name, energy, include_surrogate=True)
                        rec = signal_mse(_inv(self.restorers[name](dec_e)), signals)
                        tier_recs.append(rec)
                        batch_metrics[f"rec/{name}"] = rec
                        for key, val in tier_m.items():
                            batch_metrics[f"{key}/{name}"] = val
                    # Conditioning canary (~1e-12 when healthy); excluded from rec/mean.
                    batch_metrics[f"rec/{self.lossless_spec.name}"] = signal_mse(_inv(energy), signals)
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
        with self._use_ema_weights(), _eval_context(self._all_modules):
            mixes = self.transform.materialize_mixes()

            def _inv(e: torch.Tensor) -> torch.Tensor:
                return self.transform.inverse(e, mixes=mixes)

            energy = self.transform(signals, mixes=mixes)
            with _autocast(self.device):
                columns = [signals]
                for name in self.bottleneck.tier_names:
                    dec_e, _ = self.bottleneck.eval_tier(name, energy, include_surrogate=False)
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
            legacy_param_order=self.all_params,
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
    init_transform_from: str | Path | None = None,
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
    """Train LPAP end-to-end from scratch (default) or initialized from ``source``.

    ``run`` defaults to ``train.toml`` ``[run].name`` when omitted.
    ``init_transform_from`` loads only ``ReversibleTransform`` weights (for cross-bottleneck
    transfer such as Top-K → LPAP) and is mutually exclusive with ``source``.
    """
    if load_optimizer and source is None:
        raise ValueError("load_optimizer=True requires source")
    if source is not None and init_transform_from is not None:
        raise ConfigError("train: source and init_transform_from are mutually exclusive")

    root = Path(root)
    device = device or default_device()
    model = load_model(model_overrides)
    storage = load_storage(storage_overrides)
    config = load(TrainConfig, "train", overrides)
    run = config.run.name if run is None else run
    store = ArtifactStore(root, storage.artifacts_repo if upload else None, token=load_hf_token() if upload else None)

    init_weights = None
    init_transform_weights = None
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
    elif init_transform_from is not None:
        default_ckpt = checkpoint_file if checkpoint_file is not None else BEST
        payload = _fetch_checkpoint(store, init_transform_from, default_file=default_ckpt)
        init_transform_weights = extract_model_weights(payload, prefer_ema=True)[0]

    path = images_path or ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)
    dataset = ImageSet(load_images(path), device)
    task = LPAPTask(
        model,
        config,
        dataset,
        init_weights=init_weights,
        init_transform_weights=init_transform_weights,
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
            "init_transform_from": str(init_transform_from) if init_transform_from else None,
            "load_optimizer": load_optimizer,
        },
        run_config=config.run,
        store=store,
        progress=progress,
    )
