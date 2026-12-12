"""Shared model construction and checkpoint weight extraction for training and inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from lpap.geometry import PairGeometry
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver
from lpap.runtime.config import ModelConfig, to_dict
from lpap.surrogate import SoftLPAPSurrogate

REQUIRED_WEIGHT_KEYS: frozenset[str] = frozenset({"model", "energizer", "resolvers", "restorers", "renderer"})


@dataclass
class ModelModules:
    """Single source of truth for the clean-core LPAP module family."""

    geometries: dict[str, PairGeometry]
    energizer: ResMLP
    surrogates: nn.ModuleDict
    resolvers: nn.ModuleDict
    restorers: nn.ModuleDict
    renderer: ResMLP

    def trainable_tuple(self) -> tuple[nn.Module, ...]:
        return (self.energizer, self.surrogates, self.resolvers, self.restorers, self.renderer)

    def state_weights(self, model: ModelConfig) -> dict[str, Any]:
        return {
            "model": to_dict(model),
            "lane_hashes": {name: geom.lane_table_hash() for name, geom in self.geometries.items()},
            "energizer": {k: v.detach().cpu().clone() for k, v in self.energizer.state_dict().items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
            "renderer": {k: v.detach().cpu().clone() for k, v in self.renderer.state_dict().items()},
        }

    def load_weights(self, weights: dict[str, Any]) -> None:
        self.energizer.load_state_dict(weights["energizer"])
        if "surrogates" in weights:
            self.surrogates.load_state_dict(weights["surrogates"])
        self.resolvers.load_state_dict(weights["resolvers"])
        self.restorers.load_state_dict(weights["restorers"])
        self.renderer.load_state_dict(weights["renderer"])


def build_modules(
    model: ModelConfig,
    *,
    device: torch.device | str,
    compile_surrogate_step: bool = False,
) -> ModelModules:
    """Instantiate all clean-core LPAP modules on ``device`` from ``ModelConfig``."""
    dev = torch.device(device)
    lossy_specs = model.lossy_pairs
    geometries = {spec.name: PairGeometry(spec, model.value_count).to(dev) for spec in lossy_specs}
    energizer = ResMLP(model.value_count, model.energizer_blocks, model.resmlp_d_ff, projected=True).to(dev)
    surrogates = nn.ModuleDict(
        {
            spec.name: SoftLPAPSurrogate(
                geometries[spec.name],
                model.surrogate,
                pair_index=i,
                compile_step=compile_surrogate_step,
            ).to(dev)
            for i, spec in enumerate(lossy_specs)
        }
    )
    resolvers = nn.ModuleDict({name: Resolver(geom, model.resolver).to(dev) for name, geom in geometries.items()})
    restorers = nn.ModuleDict(
        {
            spec.name: ResMLP(model.value_count, blocks, model.resmlp_d_ff).to(dev)
            for spec, blocks in zip(lossy_specs, model.restorer_blocks, strict=True)
        }
    )
    renderer = ResMLP(model.value_count, model.renderer_blocks, model.resmlp_d_ff, projected=True).to(dev)
    return ModelModules(
        geometries=geometries,
        energizer=energizer,
        surrogates=surrogates,
        resolvers=resolvers,
        restorers=restorers,
        renderer=renderer,
    )


def extract_model_weights(payload: dict[str, Any], *, prefer_ema: bool = False) -> tuple[dict[str, Any], str]:
    """Extract ``(weights_dict, weights_kind)`` from a ``best.pt``, ``last.pt``, or raw weights payload.

    - ``prefer_ema=True`` (inspection): prefers ``task["ema"]`` when inspecting ``last.pt`` so
      evaluation semantics match ``best.pt``.
    - ``prefer_ema=False`` (training continuation): prefers top-level ``weights`` (``best.pt``)
      or ``task["weights"]`` (raw weights from ``last.pt`` when resuming optimizer + EMA separately).
    """
    task = payload.get("task")
    if prefer_ema and isinstance(task, dict):
        if isinstance(task.get("ema"), dict):
            return task["ema"], "ema"
        if isinstance(task.get("weights"), dict):
            return task["weights"], "raw"
    if isinstance(payload.get("weights"), dict):
        return payload["weights"], "eval"
    if isinstance(task, dict) and isinstance(task.get("weights"), dict):
        return task["weights"], "raw"
    return payload, "raw"
