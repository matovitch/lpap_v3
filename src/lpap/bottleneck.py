"""Pluggable energy bottlenecks between ``ReversibleTransform`` and per-tier ``restorers``.

Supported bottlenecks:
- ``"lpap"``: exact Robin Hood LPAP + ``SoftLPAPSurrogate`` STE + Reverse-Cascade ``Resolver``.
- ``"matryoshka"``: deterministic fp32 prefix truncation at fixed ``C_eff`` cutoffs (zero aux params/losses).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from jaxtyping import Float
from torch import nn
from torch.nn import functional as F

from lpap.codec import decoded_energy, frontend, resolver_through
from lpap.geometry import PairGeometry
from lpap.losses import accuracies, dib_entropy_bits, normalized_entropy, probe_ce, soft_dib_entropy_bits, soft_lpap_ce
from lpap.lpap import ExactCode, exact_code
from lpap.resolver import Resolver
from lpap.surrogate import SoftLPAPSurrogate

if TYPE_CHECKING:
    from lpap.runtime.config import ModelConfig

VALID_BOTTLENECKS: tuple[str, ...] = ("lpap", "matryoshka")


def matryoshka_cutoff(energy: Float[torch.Tensor, "batch n"], cutoff: int) -> Float[torch.Tensor, "batch n"]:
    """Exact fp32 prefix truncation: keep ``energy[..., :cutoff]``, zero-pad the remaining tail."""
    with torch.amp.autocast(device_type=energy.device.type, enabled=False):
        e = energy.float()
        n = e.shape[-1]
        if not 1 <= cutoff <= n:
            raise ValueError(f"matryoshka cutoff must lie in [1, {n}], got {cutoff}")
        if cutoff == n:
            return e
        return F.pad(e[..., :cutoff], (0, n - cutoff))


def kept_energy_share_amplitudes(amplitudes: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Mean fraction of total L2 energy retained by ``amplitudes``."""
    kept = amplitudes.detach().float().square().sum(dim=-1)
    total = energy.detach().float().square().sum(dim=-1).clamp_min(1e-12)
    return (kept / total).mean()


def support_entropy(code: ExactCode, value_count: int) -> torch.Tensor:
    counts = torch.bincount(code.sources.detach().flatten(), minlength=value_count)
    return normalized_entropy(counts)


@dataclass(frozen=True)
class TierStepResult:
    """Per-tier bottleneck output for one training batch."""

    decoded_energy: torch.Tensor
    metrics: dict[str, torch.Tensor]
    res_ce: torch.Tensor | None = None
    surr_ce: torch.Tensor | None = None
    enc_res_ce: torch.Tensor | None = None


class Bottleneck(Protocol):
    """Unified interface between ``ReversibleTransform`` and per-tier ``restorers``."""

    tier_names: tuple[str, ...]
    geometries: dict[str, PairGeometry]
    surrogates: nn.ModuleDict
    resolvers: nn.ModuleDict

    def trainable_modules(self) -> tuple[nn.Module, ...]: ...

    def clip_groups(self) -> dict[str, list[nn.Parameter]]: ...

    def state_weights(self) -> dict[str, Any]: ...

    def load_weights(self, weights: dict[str, Any]) -> None: ...

    def compile(self, *, enabled: bool, device: torch.device) -> None: ...

    def train_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        enc_res_ce_weight: float,
    ) -> TierStepResult: ...

    def eval_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        include_surrogate: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...


class LPAPBottleneck:
    """Exact LPAP + ``SoftLPAPSurrogate`` STE + Reverse-Cascade ``Resolver`` per lossy pair."""

    def __init__(
        self,
        model: ModelConfig,
        *,
        device: torch.device,
        compile_surrogate_step: bool = False,
    ) -> None:
        lossy_specs = model.lossy_pairs
        self.value_count = model.value_count
        self.tier_names: tuple[str, ...] = tuple(spec.name for spec in lossy_specs)
        self.geometries: dict[str, PairGeometry] = {
            spec.name: PairGeometry(spec, model.value_count).to(device) for spec in lossy_specs
        }
        self.surrogates = nn.ModuleDict(
            {
                spec.name: SoftLPAPSurrogate(
                    self.geometries[spec.name],
                    model.surrogate,
                    pair_index=i,
                    compile_step=compile_surrogate_step,
                ).to(device)
                for i, spec in enumerate(lossy_specs)
            }
        )
        self.resolvers = nn.ModuleDict(
            {name: Resolver(geom, model.resolver).to(device) for name, geom in self.geometries.items()}
        )
        self._run_resolvers: dict[str, Any] = {name: mod for name, mod in self.resolvers.items()}

    def trainable_modules(self) -> tuple[nn.Module, ...]:
        return (self.surrogates, self.resolvers)

    def clip_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "surr": list(self.surrogates.parameters()),
            "res": list(self.resolvers.parameters()),
        }

    def state_weights(self) -> dict[str, Any]:
        return {
            "lane_hashes": {name: geom.lane_table_hash() for name, geom in self.geometries.items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
        }

    def load_weights(self, weights: dict[str, Any]) -> None:
        if "surrogates" in weights:
            self.surrogates.load_state_dict(weights["surrogates"])
        self.resolvers.load_state_dict(weights["resolvers"])

    def compile(self, *, enabled: bool, device: torch.device) -> None:
        if enabled and device.type == "cuda":
            self._run_resolvers = {name: torch.compile(mod) for name, mod in self.resolvers.items()}
        else:
            self._run_resolvers = {name: mod for name, mod in self.resolvers.items()}

    def train_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        enc_res_ce_weight: float,
    ) -> TierStepResult:
        geom = self.geometries[name]
        surrogate: SoftLPAPSurrogate = self.surrogates[name]  # type: ignore[assignment]
        resolver = self.resolvers[name]
        run_resolver = self._run_resolvers[name]

        tokens = geom.fold(energy)
        code = exact_code(energy, geom)
        s_logits_ste, s_logits_tau = surrogate.forward_split(tokens)
        soft_h = soft_dib_entropy_bits(s_logits_ste.detach(), geom.k_max, geom.probe_count)
        surr_ce = soft_lpap_ce(s_logits_tau, code)
        inputs = frontend(tokens, code, geom, s_logits_ste)
        p_logits_through = resolver_through(resolver, inputs)
        dec_e = decoded_energy(inputs, p_logits_through, geom)
        p_logits_det = run_resolver(inputs.amplitudes.detach(), inputs.dib_weights.detach())

        r_ce = probe_ce(p_logits_det, code)
        enc_r_ce = probe_ce(p_logits_through, code) if enc_res_ce_weight > 0.0 else None

        energy_w = code.amplitudes.square()
        s_acc, s_wacc = accuracies(s_logits_ste.detach(), code.local_classes, energy_w)
        r_acc, r_wacc = accuracies(p_logits_det, code.probes, energy_w)
        metrics: dict[str, torch.Tensor] = {
            "dib_bits": dib_entropy_bits(code, geom.k_max),
            "soft_dib_bits": soft_h.detach(),
            "surr_ce": surr_ce.detach(),
            "surr_tau": surrogate.tau.detach(),
            "res_ce": r_ce.detach(),
            "surr_acc": s_acc,
            "surr_wacc": s_wacc,
            "res_acc": r_acc,
            "res_wacc": r_wacc,
            "kept_share": kept_energy_share_amplitudes(code.amplitudes, energy),
            "support_entropy": support_entropy(code, self.value_count),
        }
        return TierStepResult(
            decoded_energy=dec_e,
            metrics=metrics,
            res_ce=r_ce,
            surr_ce=surr_ce,
            enc_res_ce=enc_r_ce,
        )

    @torch.no_grad()
    def eval_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        include_surrogate: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        geom = self.geometries[name]
        tokens = geom.fold(energy)
        code = exact_code(energy, geom)
        inputs = frontend(tokens, code, geom, logits=None)
        p_logits = self.resolvers[name](inputs.amplitudes, inputs.dib_weights)
        dec_e = decoded_energy(inputs, p_logits, geom)

        energy_w = code.amplitudes.square()
        res_acc, res_wacc = accuracies(p_logits, code.probes, energy_w)
        dib_bits = dib_entropy_bits(code, geom.k_max)
        c_eff = geom.spec.bucket_count * (16.0 + dib_bits) / 16.0
        metrics: dict[str, torch.Tensor] = {
            "res_acc": res_acc,
            "res_wacc": res_wacc,
            "kept_share": kept_energy_share_amplitudes(code.amplitudes, energy),
            "support_entropy": support_entropy(code, self.value_count),
            "dib_bits": dib_bits,
            "c_eff": c_eff,
        }
        if include_surrogate:
            s_logits = self.surrogates[name](tokens)
            surr_acc, surr_wacc = accuracies(s_logits, code.local_classes, energy_w)
            metrics["surr_acc"] = surr_acc
            metrics["surr_wacc"] = surr_wacc
        return dec_e, metrics


class MatryoshkaBottleneck:
    """Parameter-free nested prefix truncation at fixed ``C_eff`` cutoffs."""

    def __init__(self, model: ModelConfig, *, device: torch.device) -> None:
        self.device = device
        specs = model.matryoshka_specs
        self.tier_names: tuple[str, ...] = tuple(name for name, _ in specs)
        self.cutoffs: dict[str, int] = dict(specs)
        self.geometries: dict[str, PairGeometry] = {}
        self.surrogates = nn.ModuleDict()
        self.resolvers = nn.ModuleDict()

    def trainable_modules(self) -> tuple[nn.Module, ...]:
        return ()

    def clip_groups(self) -> dict[str, list[nn.Parameter]]:
        return {}

    def state_weights(self) -> dict[str, Any]:
        return {}

    def load_weights(self, weights: dict[str, Any]) -> None:
        return None

    def compile(self, *, enabled: bool, device: torch.device) -> None:
        return None

    def _metrics(self, energy: torch.Tensor, cutoff: int) -> dict[str, torch.Tensor]:
        return {
            "kept_share": kept_energy_share_amplitudes(energy[..., :cutoff], energy),
            "c_eff": energy.new_tensor(float(cutoff), dtype=torch.float32),
        }

    def train_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        enc_res_ce_weight: float,
    ) -> TierStepResult:
        del enc_res_ce_weight
        cutoff = self.cutoffs[name]
        dec_e = matryoshka_cutoff(energy, cutoff)
        return TierStepResult(decoded_energy=dec_e, metrics=self._metrics(energy, cutoff))

    @torch.no_grad()
    def eval_tier(
        self,
        name: str,
        energy: torch.Tensor,
        *,
        include_surrogate: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del include_surrogate
        cutoff = self.cutoffs[name]
        return matryoshka_cutoff(energy, cutoff), self._metrics(energy, cutoff)


def build_bottleneck(
    model: ModelConfig,
    *,
    device: torch.device,
    compile_surrogate_step: bool = False,
) -> LPAPBottleneck | MatryoshkaBottleneck:
    """Instantiate the configured energy bottleneck."""
    if model.is_matryoshka:
        return MatryoshkaBottleneck(model, device=device)
    return LPAPBottleneck(model, device=device, compile_surrogate_step=compile_surrogate_step)
