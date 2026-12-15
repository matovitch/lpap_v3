"""Shared model construction and checkpoint weight extraction for training and inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from lpap.bottleneck import LPAPBottleneck, MatryoshkaBottleneck, TopKBottleneck, build_bottleneck
from lpap.geometry import PairGeometry
from lpap.resmlp import ResMLP
from lpap.reversible import ReversibleTransform
from lpap.runtime.config import ModelConfig, to_dict

CHECKPOINT_FORMAT = "reversible_v1"
REQUIRED_WEIGHT_KEYS: frozenset[str] = frozenset({"model", "transform", "restorers"})


@dataclass
class ModelModules:
    """Single source of truth for the reversible LPAP / Matryoshka / Top-K module family."""

    transform: ReversibleTransform
    bottleneck: LPAPBottleneck | MatryoshkaBottleneck | TopKBottleneck
    restorers: nn.ModuleDict

    @property
    def geometries(self) -> dict[str, PairGeometry]:
        return self.bottleneck.geometries

    @property
    def surrogates(self) -> nn.ModuleDict:
        return self.bottleneck.surrogates

    @property
    def resolvers(self) -> nn.ModuleDict:
        return self.bottleneck.resolvers

    def trainable_tuple(self) -> tuple[nn.Module, ...]:
        return (self.transform, *self.bottleneck.trainable_modules(), self.restorers)

    def state_weights(self, model: ModelConfig) -> dict[str, Any]:
        weights: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "model": to_dict(model),
            "transform": {k: v.detach().cpu().clone() for k, v in self.transform.state_dict().items()},
            "restorers": {k: v.detach().cpu().clone() for k, v in self.restorers.state_dict().items()},
        }
        weights.update(self.bottleneck.state_weights())
        return weights

    def load_weights(self, weights: dict[str, Any]) -> None:
        self.transform.load_state_dict(weights["transform"])
        self.bottleneck.load_weights(weights)
        self.restorers.load_state_dict(weights["restorers"])


def build_modules(
    model: ModelConfig,
    *,
    device: torch.device | str,
    compile_surrogate_step: bool = False,
) -> ModelModules:
    """Instantiate all reversible modules on ``device`` from ``ModelConfig``."""
    dev = torch.device(device)
    transform = ReversibleTransform(model.value_count, model.transform_blocks, model.resmlp_d_ff).to(dev)
    bottleneck = build_bottleneck(model, device=dev, compile_surrogate_step=compile_surrogate_step)
    restorers = nn.ModuleDict(
        {
            name: ResMLP(model.value_count, blocks, model.resmlp_d_ff).to(dev)
            for name, blocks in zip(bottleneck.tier_names, model.restorer_blocks, strict=True)
        }
    )
    return ModelModules(
        transform=transform,
        bottleneck=bottleneck,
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
