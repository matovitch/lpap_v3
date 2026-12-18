"""Ordered registry of self-contained checkpoint loaders for ``lpap.inspector``."""

from __future__ import annotations

from lpap.inspector.loaders.base import CheckpointLoader, IncompatibleCheckpointError, LoadedRun
from lpap.inspector.loaders.reversible_v2 import ReversibleV2Loader

LOADERS: tuple[CheckpointLoader, ...] = (ReversibleV2Loader(),)

__all__ = [
    "LOADERS",
    "CheckpointLoader",
    "IncompatibleCheckpointError",
    "LoadedRun",
    "ReversibleV2Loader",
]
