"""Frozen, self-contained loader for legacy ResMLP (separate energizer/renderer) checkpoints.

Supports ``lpap-core-*`` runs (e.g. ``lpap-core-surr-tau-s1``, ``s2``, ``s2-cd``) inside
``lpap.inspector`` without leaking legacy branches into core ``lpap``. Delete this file and
its entry in ``loaders/__init__.py`` to retire legacy support cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lpap.geometry import PairGeometry, PairSpec
from lpap.inspector.loaders.base import IncompatibleCheckpointError, LoadedRun
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver, ResolverConfig
from lpap.runtime.config import ConfigError, from_dict
from lpap.surrogate import SoftLPAPSurrogate, SurrogateConfig

_REQUIRED_KEYS: frozenset[str] = frozenset({"model", "energizer", "resolvers", "restorers", "renderer"})
_LEGACY_MIN_LOG_SIG = -4.0


@dataclass(frozen=True)
class _ResMLPv1SurrogateConfig:
    tau: tuple[float, ...]
    grad_scale: float


@dataclass(frozen=True)
class _ResMLPv1ResolverConfig:
    hidden_dim: int
    layer_count: int
    head_count: int
    sinkhorn_iters: int


@dataclass(frozen=True)
class _ResMLPv1ModelConfig:
    value_count: int
    energizer_blocks: int
    restorer_blocks: tuple[int, ...]
    renderer_blocks: int
    resmlp_d_ff: int
    surrogate: _ResMLPv1SurrogateConfig
    resolver: _ResMLPv1ResolverConfig
    pairs: tuple[PairSpec, ...]

    @property
    def lossy_pairs(self) -> tuple[PairSpec, ...]:
        return self.pairs[:-1]

    @property
    def lossless_pair(self) -> PairSpec:
        return self.pairs[-1]


class ResMLPv1Loader:
    """Instantiate archived ``ResMLP`` (separate energizer + renderer) LPAP checkpoints."""

    format_name = "resmlp_v1"

    def matches(self, weights: dict[str, Any]) -> bool:
        return _REQUIRED_KEYS <= set(weights.keys())

    def load(
        self,
        *,
        run_name: str,
        checkpoint_name: str,
        step: int,
        best_metric: float | None,
        weights: dict[str, Any],
        weights_kind: str,
        log_path: Path | None,
        device: torch.device,
    ) -> LoadedRun:
        try:
            cfg = from_dict(_ResMLPv1ModelConfig, weights["model"])
        except (ConfigError, TypeError, KeyError, ValueError) as exc:
            raise IncompatibleCheckpointError(
                f"Run '{run_name}' ({checkpoint_name}) has an incompatible {self.format_name} ModelConfig: {exc}"
            ) from exc

        lossy_specs = cfg.lossy_pairs
        geometries = {spec.name: PairGeometry(spec, cfg.value_count).to(device) for spec in lossy_specs}
        energizer = ResMLP(cfg.value_count, cfg.energizer_blocks, cfg.resmlp_d_ff, projected=True).to(device)
        renderer = ResMLP(cfg.value_count, cfg.renderer_blocks, cfg.resmlp_d_ff, projected=True).to(device)

        surr_cfg = SurrogateConfig(tau=cfg.surrogate.tau, grad_scale=cfg.surrogate.grad_scale, tau_min=(0.0,))
        surrogates = {
            spec.name: SoftLPAPSurrogate(geometries[spec.name], surr_cfg, pair_index=i, compile_step=False).to(device)
            for i, spec in enumerate(lossy_specs)
        }
        res_cfg = ResolverConfig(
            hidden_dim=cfg.resolver.hidden_dim,
            layer_count=cfg.resolver.layer_count,
            head_count=cfg.resolver.head_count,
            sinkhorn_iters=cfg.resolver.sinkhorn_iters,
            min_log_sig=_LEGACY_MIN_LOG_SIG,
        )
        resolvers = {name: Resolver(geom, res_cfg).to(device) for name, geom in geometries.items()}
        restorers = {
            spec.name: ResMLP(cfg.value_count, blocks, cfg.resmlp_d_ff).to(device)
            for spec, blocks in zip(lossy_specs, cfg.restorer_blocks, strict=True)
        }

        try:
            energizer.load_state_dict(weights["energizer"])
            renderer.load_state_dict(weights["renderer"])
            if "surrogates" in weights:
                torch.nn.ModuleDict(surrogates).load_state_dict(weights["surrogates"])
            torch.nn.ModuleDict(resolvers).load_state_dict(weights["resolvers"])
            torch.nn.ModuleDict(restorers).load_state_dict(weights["restorers"])
        except RuntimeError as exc:
            raise IncompatibleCheckpointError(
                f"Run '{run_name}' ({checkpoint_name}) weights do not match {self.format_name} modules: {exc}"
            ) from exc

        for mod in (energizer, renderer, *surrogates.values(), *resolvers.values(), *restorers.values()):
            mod.eval()

        return LoadedRun(
            run_name=run_name,
            checkpoint_name=checkpoint_name,
            step=step,
            best_metric=best_metric,
            model_config=cfg,
            geometries=geometries,
            energizer=energizer,
            surrogates=surrogates,
            resolvers=resolvers,
            restorers=restorers,
            renderer=renderer,
            log_path=log_path,
            device=device,
            weights_kind=weights_kind,
            format_name=self.format_name,
        )
