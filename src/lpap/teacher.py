"""Unified image-residual teacher interface for Phase 2 / Phase 3a (PCA or looped-back Phase 3b)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from lpap.codec import decoded_energy, frontend
from lpap.geometry import PairGeometry, PairSpec
from lpap.lpap import exact_code
from lpap.pca import RMS_EPS, PCATeacher
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, to_dict


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _select_tier_state(state: dict[str, torch.Tensor], tier_names: Sequence[str]) -> dict[str, torch.Tensor]:
    wanted = set(tier_names)
    return {key: val for key, val in state.items() if key.split(".", 1)[0] in wanted}


def _resolve_tier_names(
    teacher_model: ModelConfig,
    tier_names: Sequence[str] | None,
    rung_count: int | None,
) -> tuple[str, ...]:
    lossy_specs = [spec for spec in teacher_model.pairs if spec.bucket_count != teacher_model.value_count]
    lossy_by_name = {spec.name: spec for spec in lossy_specs}

    if tier_names is None:
        if rung_count is not None:
            needed = rung_count - 1
            if needed <= 0 or needed > len(lossy_specs):
                raise ConfigError(
                    f"LPAPTeacher requires {needed} lossy tier(s), but teacher model has "
                    f"{len(lossy_specs)} ({[s.name for s in lossy_specs]})"
                )
            return tuple(spec.name for spec in lossy_specs[:needed])
        return tuple(spec.name for spec in lossy_specs)

    resolved = tuple(tier_names)
    if not resolved:
        raise ConfigError("LPAPTeacher tier_names must not be empty")
    for name in resolved:
        if name not in lossy_by_name:
            raise ConfigError(f"unknown or non-lossy teacher tier {name!r}; available: {list(lossy_by_name)}")
    buckets = [lossy_by_name[name].bucket_count for name in resolved]
    if any(a >= b for a, b in zip(buckets, buckets[1:], strict=False)):
        raise ConfigError(f"LPAPTeacher tier_names must have strictly increasing bucket_count, got {resolved}")
    if rung_count is not None and len(resolved) != rung_count - 1:
        raise ConfigError(
            f"LPAPTeacher tier_names length ({len(resolved)}) must equal student lossy tier count ({rung_count - 1})"
        )
    return resolved


class LPAPTeacher(nn.Module):
    """Frozen Phase 3b codec teacher producing coarse-to-fine image residuals and targets.

    Given selected lossy teacher tiers ``(tier_0, ..., tier_{R-2})``, ``targets(x)`` returns
    ``(LPAP@tier_0, ..., LPAP@tier_{R-2}, x)`` and ``residuals_and_targets(x)`` returns
    ``(t_0, (t_1 - t_0)/σ_1, ..., (x - t_{R-2})/σ_{R-1})`` alongside those targets.
    """

    delta_rms: torch.Tensor

    def __init__(
        self,
        teacher_model: ModelConfig,
        tier_names: Sequence[str],
        delta_rms: Float[torch.Tensor, " d"],
    ) -> None:
        super().__init__()
        self.teacher_model = teacher_model
        self.tier_names = _resolve_tier_names(teacher_model, tier_names, rung_count=None)
        self.value_count = teacher_model.value_count
        self.rung_count = len(self.tier_names) + 1

        if delta_rms.shape != (len(self.tier_names),):
            raise ValueError(f"expected delta_rms shape {(len(self.tier_names),)}, got {tuple(delta_rms.shape)}")

        lossy_specs: list[PairSpec] = [s for s in teacher_model.pairs if s.bucket_count != self.value_count]
        spec_by_name = {s.name: s for s in lossy_specs}
        restorer_blocks = {s.name: blocks for s, blocks in zip(lossy_specs, teacher_model.restorer_blocks, strict=True)}

        self.geometries: dict[str, PairGeometry] = {
            name: PairGeometry(spec_by_name[name], self.value_count) for name in self.tier_names
        }
        self.energizer = ResMLP(
            self.value_count, teacher_model.energizer_blocks, teacher_model.resmlp_d_ff, projected=True
        )
        self.resolvers = nn.ModuleDict(
            {name: Resolver(self.geometries[name], teacher_model.resolver) for name in self.tier_names}
        )
        self.restorers = nn.ModuleDict(
            {
                name: ResMLP(self.value_count, restorer_blocks[name], teacher_model.resmlp_d_ff)
                for name in self.tier_names
            }
        )
        self.renderer = ResMLP(
            self.value_count, teacher_model.renderer_blocks, teacher_model.resmlp_d_ff, projected=True
        )
        self.register_buffer("delta_rms", delta_rms.float())

        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def _apply(self, fn: Any, recurse: bool = True) -> LPAPTeacher:
        super()._apply(fn, recurse=recurse)
        target_device = self.delta_rms.device
        for name, geom in self.geometries.items():
            if geom.lane_table.device != target_device:
                self.geometries[name] = geom.to(target_device)
        return self

    @classmethod
    @torch.no_grad()
    def from_phase3b(
        cls,
        weights: dict[str, Any],
        batches: Iterable[Float[torch.Tensor, "batch n"]],
        *,
        tier_names: Sequence[str] | None = None,
        rung_count: int | None = None,
        device: torch.device | str = "cpu",
    ) -> LPAPTeacher:
        """Build a frozen ``LPAPTeacher`` from Phase 3b weights and fit train-split ``delta_rms``."""
        if weights.get("stage") != "phase3b":
            raise ValueError(f"LPAPTeacher requires phase3b weights, got stage={weights.get('stage')!r}")
        if "model" not in weights:
            raise ConfigError("phase3b teacher checkpoint is missing embedded 'model' config")
        teacher_model = from_dict(ModelConfig, weights["model"])
        resolved_tiers = _resolve_tier_names(teacher_model, tier_names, rung_count)

        dev = torch.device(device)
        teacher = cls(
            teacher_model,
            resolved_tiers,
            delta_rms=torch.ones(len(resolved_tiers), dtype=torch.float32),
        )
        teacher.energizer.load_state_dict(weights["energizer"])
        teacher.resolvers.load_state_dict(_select_tier_state(weights["resolvers"], resolved_tiers))
        teacher.restorers.load_state_dict(_select_tier_state(weights["restorers"], resolved_tiers))
        teacher.renderer.load_state_dict(weights["renderer"])
        teacher = teacher.to(dev).eval()
        for param in teacher.parameters():
            param.requires_grad_(False)

        sq_sums = torch.zeros(len(resolved_tiers), dtype=torch.float64, device=dev)
        total_elements = 0
        for batch in batches:
            x = batch.to(dev, non_blocking=True)
            tgts = teacher.targets(x)
            total_elements += x.numel()
            for idx in range(1, len(tgts)):
                diff = (tgts[idx] - tgts[idx - 1]).to(torch.float64)
                sq_sums[idx - 1] += diff.square().sum()
        if total_elements == 0:
            raise ValueError("cannot fit LPAPTeacher delta_rms on empty dataset")
        teacher.delta_rms.copy_((sq_sums / total_elements).clamp_min(RMS_EPS).sqrt().float())
        return teacher

    @torch.no_grad()
    def targets(self, signal: Float[torch.Tensor, "batch n"]) -> tuple[torch.Tensor, ...]:
        """Run frozen exact LPAP on ``signal`` and return ``(LPAP@tier_0, ..., LPAP@tier_{R-2}, x)``."""
        x = signal.float()
        energy = self.energizer(x).float()
        tgts: list[torch.Tensor] = []
        with _autocast(x.device):
            for name in self.tier_names:
                geom = self.geometries[name]
                tokens = geom.fold(energy)
                code = exact_code(energy, geom)
                inputs = frontend(tokens, code, geom, logits=None)
                p_logits = self.resolvers[name](inputs.amplitudes, inputs.dib_weights)
                dec_e = decoded_energy(inputs, p_logits, geom)
                recon = self.renderer(self.restorers[name](dec_e))
                tgts.append(recon.float())
        tgts.append(x)
        return tuple(tgts)

    @torch.no_grad()
    def residuals_and_targets(
        self, signal: Float[torch.Tensor, "batch n"]
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Return signal-space image residuals ``(r_0, ..., r_{R-1})`` and targets ``(t_0, ..., t_{R-2}, x)``."""
        tgts = self.targets(signal)
        residuals: list[torch.Tensor] = [tgts[0]]
        for idx in range(1, len(tgts)):
            scale = self.delta_rms[idx - 1].clamp_min(RMS_EPS)
            residuals.append((tgts[idx] - tgts[idx - 1]) / scale)
        return tuple(residuals), tgts

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "lpap",
            "teacher_model": to_dict(self.teacher_model),
            "tier_names": self.tier_names,
            "delta_rms": self.delta_rms.cpu(),
            "energizer": {k: v.detach().cpu().clone() for k, v in self.energizer.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
            "renderer": {k: v.detach().cpu().clone() for k, v in self.renderer.state_dict().items()},
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | str = "cpu") -> LPAPTeacher:
        teacher_model = from_dict(ModelConfig, payload["teacher_model"])
        teacher = cls(
            teacher_model=teacher_model,
            tier_names=tuple(payload["tier_names"]),
            delta_rms=payload["delta_rms"],
        )
        teacher.energizer.load_state_dict(payload["energizer"])
        teacher.resolvers.load_state_dict(payload["resolvers"])
        teacher.restorers.load_state_dict(payload["restorers"])
        teacher.renderer.load_state_dict(payload["renderer"])
        teacher = teacher.to(device).eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        return teacher


Teacher = PCATeacher | LPAPTeacher


def teacher_from_payload(payload: dict[str, Any], device: torch.device | str = "cpu") -> Teacher:
    """Reconstruct a ``PCATeacher`` or ``LPAPTeacher`` from its serialized checkpoint payload."""
    kind = payload.get("kind")
    if kind == "pca":
        return PCATeacher.from_payload(payload, device=device)
    if kind == "lpap":
        return LPAPTeacher.from_payload(payload, device=device)
    raise ValueError(f"unknown teacher payload kind: {kind!r}")
