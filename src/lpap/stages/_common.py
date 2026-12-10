"""Shared builders, precision/compile helpers, and exact-LPAP diagnostics for v3 stages."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lpap.codec import ResolverInputs, decoded_energy, frontend, resolver_through
from lpap.data import ImageSet, ensure_images, load_images
from lpap.gallery import grid, signal_tiles, write_png
from lpap.geometry import PairGeometry, PairSpec
from lpap.losses import accuracies, amplitude_weights, dib_entropy_bits, normalized_entropy, signal_l2
from lpap.lpap import ExactCode, exact_code
from lpap.pca import PCATeacher
from lpap.resmlp import LifterStack, ResMLP
from lpap.resolver import Resolver
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, StorageConfig, from_dict, load_model, load_storage, to_dict
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.run import BEST
from lpap.surrogate import SoftLPAPSurrogate
from lpap.teacher import LPAPTeacher, Teacher

PCA_FILE = "pca.pt"


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def maybe_compile(module: nn.Module, *, enabled: bool, device: torch.device) -> nn.Module:
    if enabled and device.type == "cuda":
        return torch.compile(module)  # type: ignore[return-value]
    return module


def lossy_pairs(model: ModelConfig) -> tuple[PairSpec, ...]:
    return tuple(spec for spec in model.pairs if spec.bucket_count != model.value_count)


def lossless_pair(model: ModelConfig) -> PairSpec:
    found = [spec for spec in model.pairs if spec.bucket_count == model.value_count]
    if len(found) != 1:
        raise ValueError(f"expected exactly one lossless pair, got {[s.name for s in found]}")
    return found[0]


def build_geometries(model: ModelConfig, device: torch.device) -> dict[str, PairGeometry]:
    return {spec.name: PairGeometry(spec, model.value_count).to(device) for spec in lossy_pairs(model)}


def build_surrogates(
    model: ModelConfig,
    geometries: dict[str, PairGeometry],
    device: torch.device,
    *,
    compile_step: bool = False,
) -> nn.ModuleDict:
    use_compile = compile_step and device.type == "cuda"
    return nn.ModuleDict(
        {
            name: SoftLPAPSurrogate(geom, model.surrogate, compile_step=use_compile).to(device)
            for name, geom in geometries.items()
        }
    )


def build_resolvers(model: ModelConfig, geometries: dict[str, PairGeometry], device: torch.device) -> nn.ModuleDict:
    return nn.ModuleDict({name: Resolver(geom, model.resolver).to(device) for name, geom in geometries.items()})


def build_restorers(model: ModelConfig, device: torch.device) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            spec.name: ResMLP(model.value_count, blocks, model.resmlp_d_ff).to(device)
            for spec, blocks in zip(lossy_pairs(model), model.restorer_blocks, strict=True)
        }
    )


def build_renderer(model: ModelConfig, device: torch.device, *, projected: bool = True) -> ResMLP:
    return ResMLP(model.value_count, model.renderer_blocks, model.resmlp_d_ff, projected=projected).to(device)


def build_energizer(model: ModelConfig, device: torch.device, *, projected: bool = True) -> ResMLP:
    return ResMLP(model.value_count, model.energizer_blocks, model.resmlp_d_ff, projected=projected).to(device)


def build_lifters(model: ModelConfig, device: torch.device, *, base_projected: bool = True) -> LifterStack:
    return LifterStack(
        [spec.name for spec in model.pairs],
        model.lifter_blocks,
        model.value_count,
        model.resmlp_d_ff,
        base_projected=base_projected,
    ).to(device)


def load_dataset(
    root: Path,
    storage: StorageConfig,
    device: torch.device,
    *,
    images_path: Path | None = None,
) -> ImageSet:
    path = images_path or ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)
    return ImageSet(load_images(path), device)


def make_store(root: Path, storage: StorageConfig, *, upload: bool = True) -> ArtifactStore:
    return ArtifactStore(root, storage.artifacts_repo if upload else None)


def fetch_checkpoint(store: ArtifactStore, source: str | Path, default_file: str = BEST) -> dict[str, Any]:
    """Load a checkpoint from an explicit path or a run name in ``store``."""
    path = Path(source)
    if path.is_file():
        return checkpoint.load(path)
    fetched = store.fetch(str(source), default_file)
    if fetched is None:
        raise FileNotFoundError(f"checkpoint {source!r}/{default_file} not found locally or remotely")
    return checkpoint.load(fetched)


def extract_weights(payload: dict[str, Any]) -> dict[str, Any]:
    if "weights" in payload:
        return payload["weights"]
    if "task" in payload and isinstance(payload["task"], dict) and "weights" in payload["task"]:
        return payload["task"]["weights"]
    return payload


def extract_optimizer(payload: dict[str, Any]) -> dict[str, Any] | None:
    if "optimizer" in payload and isinstance(payload["optimizer"], dict):
        return payload["optimizer"]
    task = payload.get("task")
    if isinstance(task, dict) and isinstance(task.get("optimizer"), dict):
        return task["optimizer"]
    return None


def extract_ema(payload: dict[str, Any]) -> dict[str, Any] | None:
    if "ema" in payload and isinstance(payload["ema"], dict):
        return payload["ema"]
    task = payload.get("task")
    if isinstance(task, dict) and isinstance(task.get("ema"), dict):
        return task["ema"]
    return None


def verify_model_match(payload: dict[str, Any], model: ModelConfig, *, label: str) -> None:
    """Ensure a checkpoint's embedded ``model`` config matches the current ``ModelConfig``."""
    raw = payload.get("model")
    if raw is None:
        raise ConfigError(f"{label} is missing embedded 'model' config")
    saved = from_dict(ModelConfig, raw)
    if saved != model:
        cur = to_dict(model)
        prev = to_dict(saved)
        diffs = [k for k in cur if cur[k] != prev.get(k)]
        raise ConfigError(f"{label} model config mismatch on {diffs}: checkpoint={prev}, current={cur}")


def fetch_teacher_checkpoint(
    store: ArtifactStore,
    source: str | Path,
    *,
    filename: str | None = None,
) -> dict[str, Any]:
    """Load a Phase 1 PCA or Phase 3b teacher checkpoint from a path or run name."""
    path = Path(source)
    if path.is_file():
        return checkpoint.load(path)
    if filename is not None:
        return fetch_checkpoint(store, source, default_file=filename)
    for candidate in (BEST, PCA_FILE):
        fetched = store.fetch(str(source), candidate)
        if fetched is not None:
            return checkpoint.load(fetched)
    raise FileNotFoundError(f"teacher checkpoint {source!r} ({BEST} or {PCA_FILE}) not found locally or remotely")


def build_teacher_from_checkpoint(
    payload: dict[str, Any],
    *,
    model: ModelConfig,
    device: torch.device,
    label: str,
    tier_names: Sequence[str] | None = None,
    load_batches: Any = None,
) -> Teacher:
    """Instantiate a frozen ``PCATeacher`` or ``LPAPTeacher`` from a fetched checkpoint payload."""
    if "pca" in payload or payload.get("stage") == "phase1":
        if tier_names is not None:
            raise ConfigError("teacher_tiers is only valid for a Phase 3b LPAP teacher, not PCA")
        verify_model_match(payload, model, label=f"PCA checkpoint {label}")
        pca_data = payload["pca"] if "pca" in payload else payload
        return PCATeacher.from_payload(pca_data, device=device)

    weights = extract_ema(payload) or extract_weights(payload)
    if weights.get("stage") == "phase3b":
        raw_teacher_model = weights.get("model")
        if raw_teacher_model is None:
            raise ConfigError(f"Phase 3b teacher checkpoint {label} is missing embedded 'model' config")
        teacher_model = from_dict(ModelConfig, raw_teacher_model)
        if teacher_model.value_count != model.value_count:
            raise ConfigError(
                f"Phase 3b teacher value_count={teacher_model.value_count} does not match student {model.value_count}"
            )
        if load_batches is None:
            raise ValueError("Phase 3b LPAPTeacher requires training batches to compute delta_rms")
        return LPAPTeacher.from_phase3b(
            weights,
            batches=load_batches(),
            tier_names=tier_names,
            rung_count=len(model.pairs),
            device=device,
        )

    raise ValueError(
        f"unsupported teacher checkpoint {label}: expected Phase 1 PCA ('pca.pt') or Phase 3b checkpoint, "
        f"got stage={weights.get('stage')!r}"
    )


@contextlib.contextmanager
def eval_context(modules: Sequence[nn.Module]) -> Iterator[None]:
    """Switch modules to eval mode, restoring their previous train/eval state on exit."""
    was_training = [m.training for m in modules]
    for m in modules:
        m.eval()
    try:
        yield
    finally:
        for m, prev in zip(modules, was_training, strict=True):
            m.train(prev)


def kept_energy_share(code: ExactCode, energy: torch.Tensor) -> torch.Tensor:
    kept = code.amplitudes.detach().float().square().sum(dim=-1)
    total = energy.detach().float().square().sum(dim=-1).clamp_min(1e-12)
    return (kept / total).mean()


def support_entropy(code: ExactCode, value_count: int) -> torch.Tensor:
    counts = torch.bincount(code.sources.detach().flatten(), minlength=value_count)
    return normalized_entropy(counts)


@dataclass(frozen=True)
class TierTrainOutputs:
    recon: torch.Tensor
    code: ExactCode
    surr_logits: torch.Tensor
    res_logits_det: torch.Tensor
    res_logits_through: torch.Tensor


def clip_param_groups(
    groups: Mapping[str, Sequence[nn.Parameter]],
    max_norm: float,
) -> dict[str, torch.Tensor]:
    """Clip each disjoint parameter group independently and return per-group + combined pre-clip L2 norms."""
    metrics: dict[str, torch.Tensor] = {}
    sq_total: torch.Tensor | None = None
    for name, params in groups.items():
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm).detach()
        metrics[f"grad_norm/{name}"] = norm
        sq = norm.float().square()
        sq_total = sq if sq_total is None else sq_total + sq
    if sq_total is not None:
        metrics["grad_norm"] = sq_total.sqrt()
    return metrics


def lossy_tier_train_forward(
    energy: torch.Tensor,
    geometry: PairGeometry,
    *,
    surrogate: nn.Module,
    resolver: nn.Module,
    run_resolver: nn.Module,
    run_restorer: nn.Module,
    run_renderer: nn.Module,
) -> TierTrainOutputs:
    """Run one lossy tier's FOUNDATION §2 forward (exact LPAP + SoftLPAP STE) and detached resolver CE head."""
    tokens = geometry.fold(energy)
    code = exact_code(energy, geometry)
    s_logits = surrogate(tokens)
    inputs = frontend(tokens, code, geometry, s_logits)
    p_logits_through = resolver_through(resolver, inputs)
    dec_e = decoded_energy(inputs, p_logits_through, geometry)
    recon = run_renderer(run_restorer(dec_e))

    amp_det, dib_w_det = resolver_inputs_detached(inputs)
    p_logits_det = run_resolver(amp_det, dib_w_det)
    return TierTrainOutputs(
        recon=recon,
        code=code,
        surr_logits=s_logits.detach(),
        res_logits_det=p_logits_det,
        res_logits_through=p_logits_through,
    )


@torch.no_grad()
def evaluate_tier_exact(
    energy: torch.Tensor,
    target: torch.Tensor,
    geometry: PairGeometry,
    *,
    surrogate: nn.Module | None,
    resolver: nn.Module,
    restorer: nn.Module,
    renderer: nn.Module,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run exact LPAP forward for one lossy tier and return ``(reconstruction, metrics)``."""
    tokens = geometry.fold(energy)
    code = exact_code(energy, geometry)
    inputs = frontend(tokens, code, geometry, logits=None)
    p_logits = resolver(inputs.amplitudes, inputs.dib_weights)
    dec_e = decoded_energy(inputs, p_logits, geometry)
    recon = renderer(restorer(dec_e))

    weights = amplitude_weights(code)
    res_acc, res_wacc = accuracies(p_logits, code.probes, weights)
    dib_bits = dib_entropy_bits(code, geometry.spec.k_max)
    c_eff = geometry.spec.bucket_count * (16.0 + dib_bits) / 16.0
    metrics: dict[str, torch.Tensor] = {
        "rec": signal_l2(recon, target),
        "res_acc": res_acc,
        "res_wacc": res_wacc,
        "kept_share": kept_energy_share(code, energy),
        "support_entropy": support_entropy(code, geometry.value_count),
        "dib_bits": dib_bits,
        "c_eff": c_eff,
    }
    if surrogate is not None:
        s_logits = surrogate(tokens)
        surr_acc, surr_wacc = accuracies(s_logits, code.local_classes, weights)
        metrics["surr_acc"] = surr_acc
        metrics["surr_wacc"] = surr_wacc
    return recon, metrics


def resolve_configs(
    model_overrides: dict[str, Any] | None = None,
    storage_overrides: dict[str, Any] | None = None,
) -> tuple[ModelConfig, StorageConfig]:
    return load_model(model_overrides), load_storage(storage_overrides)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def slice_exact_code(code: ExactCode, start: int, end: int) -> ExactCode:
    return ExactCode(
        amplitudes=code.amplitudes[start:end],
        dibs=code.dibs[start:end],
        probes=code.probes[start:end],
        sources=code.sources[start:end],
        local_classes=code.local_classes[start:end],
    )


def resolver_inputs_detached(inputs: ResolverInputs) -> tuple[torch.Tensor, torch.Tensor]:
    return inputs.amplitudes.detach(), inputs.dib_weights.detach()


def write_signal_gallery(path: Path, rows: Sequence[torch.Tensor]) -> Path:
    return write_png(path, grid([signal_tiles(row) for row in rows]))
