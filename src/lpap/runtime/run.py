"""Foreground training loop: step target, wall-clock budget, interrupt = save (FOUNDATION §3).

No background threads or daemons; the loop runs synchronously inside the
notebook cell that called it (``gpu_stats()`` shells out briefly to
``nvidia-smi`` when writing heartbeats). A kernel interrupt is caught: the
checkpoint is saved and uploaded, then the call returns normally. Re-running
the cell resumes.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from lpap.runtime import checkpoint, notify
from lpap.runtime.config import ConfigError
from lpap.runtime.hub import ArtifactStore
from lpap.runtime.log import MetricLog

LAST = "last.pt"
BEST = "best.pt"
LOG = "log.sqlite"
STATUS = "status.json"
GALLERY = "gallery.png"


@dataclass(frozen=True)
class RunConfig:
    name: str
    steps: int
    budget_minutes: float
    log_every: int
    validate_every: int
    checkpoint_every: int
    upload_every: int

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ConfigError(f"run.name: expected non-empty string, got {self.name!r}")
        if "/" in self.name or "\\" in self.name:
            raise ConfigError(f"run.name: path separators not allowed, got {self.name!r}")
        if self.steps <= 0:
            raise ConfigError(f"run.steps: expected positive int, got {self.steps!r}")
        if not math.isfinite(self.budget_minutes) or self.budget_minutes <= 0.0:
            raise ConfigError(f"run.budget_minutes: expected positive finite float, got {self.budget_minutes!r}")
        for field_name in ("log_every", "validate_every", "checkpoint_every", "upload_every"):
            value = getattr(self, field_name)
            if value <= 0:
                raise ConfigError(f"run.{field_name}: expected positive int, got {value!r}")


class Task(Protocol):
    """One stage's trainable state. ``train_step`` metrics may stay on device.

    Optional: ``gallery(path)`` writes a review image after each validation.
    """

    best_metric: str

    def train_step(self) -> Mapping[str, torch.Tensor | float]: ...

    def validate(self) -> Mapping[str, float]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def weights(self) -> dict[str, Any]: ...


@dataclass
class RunResult:
    run: str
    step: int
    reason: str
    best: float
    elapsed_minutes: float
    last_train: dict[str, float] = field(default_factory=dict)
    last_validation: dict[str, float] = field(default_factory=dict)


ProgressFn = Callable[[dict[str, Any]], None]


def load_freshest_checkpoint(
    store: ArtifactStore,
    run: str,
    filename: str,
) -> tuple[dict[str, Any], bool] | None:
    """Load ``run/filename``, picking whichever of local or remote has the higher ``step``.

    Returns ``(payload, from_remote)`` or ``None`` if absent locally and remotely.
    Never overwrites a newer local file with an older remote one (e.g. after a failed upload),
    while preventing stale local files from shadowing newer remote checkpoints.
    """
    local_path = store.local(run, filename)
    if not local_path.is_file():
        fetched = store.fetch(run, filename)
        if fetched is None:
            return None
        return checkpoint.load(fetched), True
    local_state = checkpoint.load(local_path)
    if not store.remote:
        return local_state, False
    remote_copy = store.fetch_remote_copy(run, filename)
    if remote_copy is None:
        return local_state, False
    remote_state = checkpoint.load(remote_copy)
    local_step = int(local_state.get("step", -1))
    remote_step = int(remote_state.get("step", -1))
    if remote_step > local_step:
        refreshed = store.fetch(run, filename, refresh=True)
        return (checkpoint.load(refreshed) if refreshed is not None else remote_state), True
    return local_state, False


def run(
    task: Task,
    *,
    run: str,
    config: Mapping[str, Any],
    run_config: RunConfig,
    store: ArtifactStore,
    progress: ProgressFn | None = None,
) -> RunResult:
    """Train ``task`` until the step target, the budget or an interrupt."""
    started = time.monotonic()
    step, best = 0, math.inf
    resumed = load_freshest_checkpoint(store, run, LAST)
    if resumed is not None:
        state, from_remote = resumed
        task.load_state_dict(state["task"])
        checkpoint.set_rng_state(state["rng"])
        step, best = state["step"], state["best"]
        store.fetch(run, LOG, refresh=from_remote)
        store.fetch(run, GALLERY, refresh=from_remote)
    log = MetricLog(store.local(run, LOG), start_step=step, config=config)
    val_history = log.series("validation", task.best_metric)
    best_step: int | None = min(val_history, key=lambda pair: pair[1])[0] if val_history else None
    status = _Status(store.root / STATUS, run=run, target=run_config.steps)
    gallery_path = store.local(run, GALLERY)
    log_path = store.local(run, LOG)

    def make_event(**extra: Any) -> dict[str, Any]:
        return {
            "step": step,
            "target": run_config.steps,
            "best": best,
            "best_step": best_step,
            "best_metric": task.best_metric,
            "log": log_path,
            "gallery": gallery_path if gallery_path.is_file() else None,
            **extra,
        }

    def save_last() -> None:
        payload = {
            "task": task.state_dict(),
            "rng": checkpoint.rng_state(),
            "step": step,
            "best": best,
            "config": dict(config),
        }
        checkpoint.save(payload, store.local(run, LAST))

    def save_best(value: float) -> None:
        payload = {"weights": task.weights(), "step": step, "value": value, "config": dict(config)}
        checkpoint.save(payload, store.local(run, BEST))

    reason = "target"
    gallery = getattr(task, "gallery", None)
    # Per-metric counts: tasks may report a metric only on some steps.
    window: dict[str, torch.Tensor | float] = {}
    counts: dict[str, int] = {}
    train_metrics: dict[str, float] = {}
    validation: dict[str, float] = {}
    best_dirty = False
    try:
        status.write("running", step, {})
        while step < run_config.steps:
            if time.monotonic() - started > 60.0 * run_config.budget_minutes:
                reason = "budget"
                break
            metrics = task.train_step()
            step += 1
            for name, value in metrics.items():
                window[name] = window.get(name, 0.0) + (value.detach() if torch.is_tensor(value) else value)
                counts[name] = counts.get(name, 0) + 1
            if step % run_config.log_every == 0:
                train_metrics = {name: float(value) / counts[name] for name, value in window.items()}
                window, counts = {}, {}
                if not all(math.isfinite(value) for value in train_metrics.values()):
                    raise FloatingPointError(f"non-finite training metrics at step {step}: {train_metrics}")
                log.write(step, "train", train_metrics)
                status.write("running", step, train_metrics)
                if progress:
                    progress(make_event(train=train_metrics))
            if step % run_config.validate_every == 0 or step == run_config.steps:
                validation = dict(task.validate())
                log.write(step, "validation", validation)
                if validation[task.best_metric] < best:
                    best = validation[task.best_metric]
                    best_step = step
                    save_best(best)
                    if gallery is not None:
                        gallery(gallery_path)
                    best_dirty = True
                if progress:
                    progress(make_event(validation=validation))
            if step % run_config.checkpoint_every == 0:
                save_last()
            if step % run_config.upload_every == 0:
                try:
                    _upload(store, run, step, best_dirty)
                    best_dirty = False
                except Exception as upload_error:
                    warnings.warn(
                        f"periodic upload at step {step} failed ({type(upload_error).__name__}: {upload_error}); "
                        "continuing training and retrying on next upload interval",
                        RuntimeWarning,
                        stacklevel=2,
                    )
    except KeyboardInterrupt:
        reason = "interrupt"
    except BaseException as error:
        # Intentionally do NOT overwrite last.pt on unexpected errors (e.g. non-finite metrics
        # or OOM) so a corrupted state never clobbers the last known-good periodic checkpoint.
        log.close()
        status.write("failed", step, train_metrics)
        notify.send(f"lpap {run} failed", f"step {step}: {type(error).__name__}: {error}", priority=1)
        raise
    try:
        save_last()
        log.close()
        _upload(store, run, step, best_dirty)
    except BaseException as error:
        log.close()
        status.write("failed", step, train_metrics)
        notify.send(f"lpap {run} finalize failed", f"step {step}: {type(error).__name__}: {error}", priority=1)
        raise
    elapsed = (time.monotonic() - started) / 60.0
    status.write(reason, step, train_metrics)
    notify.send(f"lpap {run}: {reason}", f"step {step}/{run_config.steps}, best {best:.5g}, {elapsed:.0f} min")
    return RunResult(run, step, reason, best, elapsed, train_metrics, validation)


def _upload(store: ArtifactStore, run: str, step: int, best_dirty: bool) -> None:
    files = [LAST, LOG] + ([BEST, GALLERY] if best_dirty else [])
    store.push(run, files, f"{run}: step {step}")


GPU_QUERY = "utilization.gpu,power.draw,power.limit,memory.used,memory.total"
GPU_EVERY_SECONDS = 10.0


def gpu_stats() -> dict[str, float]:
    """First GPU's ``nvidia-smi`` readings (utilization %, watts, MiB); empty when unavailable."""
    try:
        line = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout.splitlines()[0]
        return {key: float(value) for key, value in zip(GPU_QUERY.split(","), line.split(","), strict=True)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return {}


class _Status:
    """Heartbeat file, readable through the molab file API without the kernel."""

    def __init__(self, path: Path, *, run: str, target: int) -> None:
        self.path = path
        self.run = run
        self.target = target
        self.started = time.time()
        self.gpu: dict[str, float] = {}
        self.gpu_sampled = -math.inf

    def write(self, state: str, step: int, metrics: Mapping[str, float]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Throttled: nvidia-smi takes tens of milliseconds.
        if time.monotonic() - self.gpu_sampled > GPU_EVERY_SECONDS:
            self.gpu, self.gpu_sampled = gpu_stats(), time.monotonic()
        payload = {
            "gpu": self.gpu,
            "state": state,
            "run": self.run,
            "step": step,
            "target": self.target,
            "metrics": dict(metrics),
            "started": self.started,
            "heartbeat": time.time(),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, self.path)
