"""Shared types and loader protocol for checkpoint-format-specific inspector loaders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from lpap.geometry import PairGeometry
from lpap.model import CHECKPOINT_FORMAT
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver
from lpap.surrogate import SoftLPAPSurrogate


class IncompatibleCheckpointError(ValueError):
    """Raised when no registered inspector loader can instantiate a checkpoint."""


@dataclass
class LoadedRun:
    """Instantiated LPAP model loaded from any supported checkpoint format."""

    run_name: str
    checkpoint_name: str
    step: int
    best_metric: float | None
    model_config: Any
    geometries: dict[str, PairGeometry]
    energizer: Callable[[torch.Tensor], torch.Tensor]
    surrogates: dict[str, SoftLPAPSurrogate]
    resolvers: dict[str, Resolver]
    restorers: dict[str, ResMLP]
    renderer: Callable[[torch.Tensor], torch.Tensor]
    log_path: Path | None
    device: torch.device
    weights_kind: str = "eval"
    format_name: str = CHECKPOINT_FORMAT


class CheckpointLoader(Protocol):
    """Self-contained loader for one checkpoint schema."""

    format_name: str

    def matches(self, weights: dict[str, Any]) -> bool: ...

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
    ) -> LoadedRun: ...
