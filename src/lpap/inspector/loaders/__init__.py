"""Ordered registry of self-contained checkpoint loaders for ``lpap.inspector``."""

from __future__ import annotations

from lpap.inspector.loaders.base import CheckpointLoader, IncompatibleCheckpointError, LoadedRun
from lpap.inspector.loaders.resmlp_v1 import ResMLPv1Loader
from lpap.inspector.loaders.reversible_v1 import ReversibleV1Loader

LOADERS: tuple[CheckpointLoader, ...] = (
    ReversibleV1Loader(),
    ResMLPv1Loader(),
)

__all__ = [
    "LOADERS",
    "CheckpointLoader",
    "IncompatibleCheckpointError",
    "LoadedRun",
    "ResMLPv1Loader",
    "ReversibleV1Loader",
]
