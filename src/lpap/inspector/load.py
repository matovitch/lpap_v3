"""Checkpoint loading, run discovery, and SQLite metric log parsing."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lpap.data import ImageSet, ensure_images, load_images
from lpap.geometry import PairGeometry
from lpap.model import REQUIRED_WEIGHT_KEYS, build_modules, extract_model_weights
from lpap.resmlp import ResMLP
from lpap.resolver import Resolver
from lpap.runtime import checkpoint
from lpap.runtime.config import ConfigError, ModelConfig, from_dict, load_storage
from lpap.runtime.hub import ArtifactStore, load_hf_token
from lpap.surrogate import SoftLPAPSurrogate


class IncompatibleCheckpointError(ValueError):
    """Raised when a checkpoint belongs to an archived/legacy format."""


@dataclass
class LoadedRun:
    """Instantiated clean-core model loaded from a checkpoint."""

    run_name: str
    checkpoint_name: str
    step: int
    best_metric: float | None
    model_config: ModelConfig
    geometries: dict[str, PairGeometry]
    energizer: ResMLP
    surrogates: dict[str, SoftLPAPSurrogate]
    resolvers: dict[str, Resolver]
    restorers: dict[str, ResMLP]
    renderer: ResMLP
    log_path: Path | None
    device: torch.device
    weights_kind: str = "eval"


def default_store(root: str | Path = "lpap_root", *, offline: bool = False) -> ArtifactStore:
    """Construct an ``ArtifactStore`` wired to ``storage.toml`` + ``secrets.toml``."""
    storage = load_storage()
    repo_id = None if offline else storage.artifacts_repo
    token = None if offline else load_hf_token()
    return ArtifactStore(Path(root), repo_id, token=token)


def load_local_dataset(root: str | Path = "lpap_root") -> ImageSet:
    """Load the mmap-backed uint8 ``ImageSet`` on CPU (downloads if missing)."""
    storage = load_storage()
    path = ensure_images(Path(root), bucket=storage.images_bucket, remote=storage.images_remote)
    return ImageSet(load_images(path), device="cpu")


def list_available_runs(store: ArtifactStore, *, include_remote: bool = True) -> dict[str, list[str]]:
    """Return ``{run_name: sorted(filenames)}`` for runs having a checkpoint or log."""
    all_runs = store.list_runs(include_remote=include_remote)
    return {
        name: files for name, files in all_runs.items() if any(f in files for f in ("best.pt", "last.pt", "log.sqlite"))
    }


def load_run(
    store: ArtifactStore,
    run_name: str,
    *,
    checkpoint_name: str = "best.pt",
    device: torch.device | str | None = None,
    refresh: bool = False,
) -> LoadedRun:
    """Fetch and instantiate a clean-core LPAP checkpoint."""
    ckpt_path = store.fetch(run_name, checkpoint_name, refresh=refresh)
    if ckpt_path is None:
        raise FileNotFoundError(f"Checkpoint {run_name}/{checkpoint_name} not found locally or on Hugging Face.")
    log_path = store.fetch(run_name, "log.sqlite", refresh=refresh)

    payload = checkpoint.load(ckpt_path)
    weights, weights_kind = extract_model_weights(payload, prefer_ema=True)
    missing = REQUIRED_WEIGHT_KEYS - set(weights.keys())
    if missing:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) is not a clean-core checkpoint "
            f"(missing keys: {sorted(missing)}). Legacy phased checkpoints are archived on branch 'archive/phased-pipeline'."
        )
    try:
        model_cfg = from_dict(ModelConfig, weights["model"])
    except (ConfigError, TypeError, KeyError, ValueError) as exc:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) has an incompatible ModelConfig: {exc}"
        ) from exc

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modules = build_modules(model_cfg, device=dev, compile_surrogate_step=False)
    try:
        modules.load_weights(weights)
    except RuntimeError as exc:
        raise IncompatibleCheckpointError(
            f"Run '{run_name}' ({checkpoint_name}) weights do not match clean-core modules: {exc}"
        ) from exc

    for mod in modules.trainable_tuple():
        mod.eval()

    step = int(payload.get("step", 0))
    best_val = payload.get("value") if "value" in payload else payload.get("best")
    best_metric = float(best_val) if isinstance(best_val, (int, float)) else None

    return LoadedRun(
        run_name=run_name,
        checkpoint_name=checkpoint_name,
        step=step,
        best_metric=best_metric,
        model_config=model_cfg,
        geometries=modules.geometries,
        energizer=modules.energizer,
        surrogates={k: v for k, v in modules.surrogates.items()},  # type: ignore[misc]
        resolvers={k: v for k, v in modules.resolvers.items()},  # type: ignore[misc]
        restorers={k: v for k, v in modules.restorers.items()},  # type: ignore[misc]
        renderer=modules.renderer,
        log_path=log_path,
        device=dev,
        weights_kind=weights_kind,
    )


@dataclass(frozen=True)
class RunLogData:
    """Parsed SQLite metric history + session configs."""

    series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    sessions: list[dict[str, Any]]

    def get(self, split: str, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        return self.series.get((split, name))

    def latest(self, split: str, name: str) -> tuple[int, float] | None:
        item = self.series.get((split, name))
        if item is None or len(item[0]) == 0:
            return None
        return int(item[0][-1]), float(item[1][-1])


def read_run_log(log_path: Path | None) -> RunLogData:
    """Read all metric series and session metadata from ``log.sqlite``."""
    if log_path is None or not log_path.is_file():
        return RunLogData(series={}, sessions=[])
    conn = sqlite3.connect(f"file:{log_path}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT split, name, step, value FROM metrics ORDER BY split, name, step").fetchall()
        sess_rows = conn.execute(
            "SELECT session, started, start_step, config_json FROM sessions ORDER BY session"
        ).fetchall()
    finally:
        conn.close()

    grouped: dict[tuple[str, str], tuple[list[int], list[float]]] = {}
    for split, name, step, value in rows:
        steps, vals = grouped.setdefault((split, name), ([], []))
        steps.append(int(step))
        vals.append(float(value))

    series = {k: (np.asarray(v[0], dtype=np.int64), np.asarray(v[1], dtype=np.float64)) for k, v in grouped.items()}
    sessions = []
    for sid, started, start_step, cfg_json in sess_rows:
        try:
            cfg = json.loads(cfg_json)
        except json.JSONDecodeError:
            cfg = {}
        sessions.append({"session": sid, "started": started, "start_step": start_step, "config": cfg})
    return RunLogData(series=series, sessions=sessions)
