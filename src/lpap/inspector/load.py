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
from lpap.inspector.loaders import LOADERS, IncompatibleCheckpointError, LoadedRun
from lpap.model import extract_model_weights
from lpap.runtime import checkpoint
from lpap.runtime.config import load_storage
from lpap.runtime.hub import ArtifactStore, load_hf_token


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
    """Fetch and instantiate any supported LPAP checkpoint via registered loaders."""
    ckpt_path = store.fetch(run_name, checkpoint_name, refresh=refresh)
    if ckpt_path is None:
        raise FileNotFoundError(f"Checkpoint {run_name}/{checkpoint_name} not found locally or on Hugging Face.")
    log_path = store.fetch(run_name, "log.sqlite", refresh=refresh)

    payload = checkpoint.load(ckpt_path)
    weights, weights_kind = extract_model_weights(payload, prefer_ema=True)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    step = int(payload.get("step", 0))
    best_val = payload.get("value") if "value" in payload else payload.get("best")
    best_metric = float(best_val) if isinstance(best_val, (int, float)) else None

    for loader in LOADERS:
        if loader.matches(weights):
            return loader.load(
                run_name=run_name,
                checkpoint_name=checkpoint_name,
                step=step,
                best_metric=best_metric,
                weights=weights,
                weights_kind=weights_kind,
                log_path=log_path,
                device=dev,
            )

    supported = [loader.format_name for loader in LOADERS]
    raise IncompatibleCheckpointError(
        f"Run '{run_name}' ({checkpoint_name}) is not a supported checkpoint format "
        f"(keys: {sorted(weights.keys())}; supported loaders: {supported})."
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


__all__ = [
    "IncompatibleCheckpointError",
    "LoadedRun",
    "RunLogData",
    "default_store",
    "list_available_runs",
    "load_local_dataset",
    "load_run",
    "read_run_log",
]
