"""Loader for current reversible-transform checkpoints (``format == 'reversible_v1'``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from lpap.inspector.loaders.base import IncompatibleCheckpointError, LoadedRun
from lpap.model import CHECKPOINT_FORMAT, REQUIRED_WEIGHT_KEYS, build_modules
from lpap.runtime.config import ConfigError, ModelConfig, from_dict


class ReversibleV1Loader:
    """Instantiate current core ``ReversibleTransform`` LPAP checkpoints."""

    format_name = CHECKPOINT_FORMAT

    def matches(self, weights: dict[str, Any]) -> bool:
        if weights.get("format") == CHECKPOINT_FORMAT:
            return True
        return REQUIRED_WEIGHT_KEYS <= set(weights.keys())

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
            model_cfg = from_dict(ModelConfig, weights["model"])
        except (ConfigError, TypeError, KeyError, ValueError) as exc:
            raise IncompatibleCheckpointError(
                f"Run '{run_name}' ({checkpoint_name}) has an incompatible {self.format_name} ModelConfig: {exc}"
            ) from exc

        modules = build_modules(model_cfg, device=device, compile_surrogate_step=False)
        try:
            modules.load_weights(weights)
        except RuntimeError as exc:
            raise IncompatibleCheckpointError(
                f"Run '{run_name}' ({checkpoint_name}) weights do not match {self.format_name} modules: {exc}"
            ) from exc

        for mod in modules.trainable_tuple():
            mod.eval()

        # Pre-materialize orthogonal mix matrices once for frozen eval inference.
        with torch.no_grad():
            mixes = modules.transform.materialize_mixes()

        def _energize(x: torch.Tensor) -> torch.Tensor:
            return modules.transform(x, mixes=mixes)

        def _render(e: torch.Tensor) -> torch.Tensor:
            return modules.transform.inverse(e, mixes=mixes)

        return LoadedRun(
            run_name=run_name,
            checkpoint_name=checkpoint_name,
            step=step,
            best_metric=best_metric,
            model_config=model_cfg,
            geometries=modules.geometries,
            energizer=_energize,
            surrogates={k: v for k, v in modules.surrogates.items()},  # type: ignore[misc]
            resolvers={k: v for k, v in modules.resolvers.items()},  # type: ignore[misc]
            restorers={k: v for k, v in modules.restorers.items()},  # type: ignore[misc]
            renderer=_render,
            log_path=log_path,
            device=device,
            weights_kind=weights_kind,
            format_name=self.format_name,
        )
