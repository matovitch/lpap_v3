"""Shared model construction and checkpoint weight extraction for training and inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from lpap.geometry import PairGeometry
from lpap.resmlp import ResMLP
from lpap.resolver import CoordGraph, Resolver
from lpap.reversible import ReversibleTransform
from lpap.runtime.config import ModelConfig, to_dict
from lpap.runtime.optim import unique_params
from lpap.surrogate import SoftLPAPSurrogate

CHECKPOINT_FORMAT = "reversible_v2"
REQUIRED_WEIGHT_KEYS: frozenset[str] = frozenset({"model", "transform", "surrogates", "resolvers", "restorers"})


@dataclass
class ModelModules:
    """Single source of truth for the reversible LPAP module family."""

    transform: ReversibleTransform
    geometries: dict[str, PairGeometry]
    shared_graph: CoordGraph | None
    surrogates: nn.ModuleDict
    resolvers: nn.ModuleDict
    restorers: nn.ModuleDict

    @property
    def tier_names(self) -> tuple[str, ...]:
        return tuple(self.geometries.keys())

    def trainable_tuple(self) -> tuple[nn.Module, ...]:
        return (self.transform, self.surrogates, self.resolvers, self.restorers)

    def named_groups(self) -> dict[str, nn.Module]:
        return {
            "transform": self.transform,
            "restorer": self.restorers,
            "surr": self.surrogates,
            "res": self.resolvers,
        }

    def clip_groups(self) -> dict[str, list[nn.Parameter]]:
        return {name: unique_params((mod,)) for name, mod in self.named_groups().items()}

    def all_params(self) -> list[nn.Parameter]:
        return unique_params(self.trainable_tuple())

    def state_weights(self, model: ModelConfig) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "model": to_dict(model),
            "lane_hashes": {name: geom.lane_table_hash() for name, geom in self.geometries.items()},
            "transform": {k: v.detach().cpu().clone() for k, v in self.transform.state_dict().items()},
            "surrogates": {k: v.detach().cpu().clone() for k, v in self.surrogates.state_dict().items()},
            "resolvers": {k: v.detach().cpu().clone() for k, v in self.resolvers.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
        }

    def load_weights(self, weights: dict[str, Any]) -> None:
        self.transform.load_state_dict(weights["transform"])
        self.surrogates.load_state_dict(weights["surrogates"])
        self.resolvers.load_state_dict(weights["resolvers"])
        self.restorers.load_state_dict(weights["restorers"])


def build_modules(
    model: ModelConfig,
    *,
    device: torch.device | str,
    compile_steps: bool = False,
) -> ModelModules:
    """Instantiate all LPAP modules on ``device`` from ``ModelConfig``."""
    dev = torch.device(device)
    lossy_specs = model.lossy_pairs
    transform = ReversibleTransform(
        model.value_count,
        model.transform_blocks,
        model.resmlp_d_ff,
        input_offset=model.input_offset,
    ).to(dev)
    geometries = {spec.name: PairGeometry(spec, model.value_count).to(dev) for spec in lossy_specs}
    shared_graph = (
        CoordGraph(model.value_count, model.resolver.hidden_dim).to(dev) if model.resolver.share_graph else None
    )
    surrogates = nn.ModuleDict(
        {
            spec.name: SoftLPAPSurrogate(
                geometries[spec.name],
                model.surrogate,
                pair_index=i,
                compile_step=compile_steps,
            ).to(dev)
            for i, spec in enumerate(lossy_specs)
        }
    )
    resolvers = nn.ModuleDict(
        {
            name: Resolver(
                geom,
                model.resolver,
                shared_graph=shared_graph,
                compile_sinkhorn=compile_steps,
            ).to(dev)
            for name, geom in geometries.items()
        }
    )
    restorers = nn.ModuleDict(
        {
            spec.name: ResMLP(model.value_count, blocks, model.resmlp_d_ff).to(dev)
            for spec, blocks in zip(lossy_specs, model.restorer_blocks, strict=True)
        }
    )
    return ModelModules(
        transform=transform,
        geometries=geometries,
        shared_graph=shared_graph,
        surrogates=surrogates,
        resolvers=resolvers,
        restorers=restorers,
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
