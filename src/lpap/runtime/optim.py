"""AdamW optimizer (per-module LR + decay/no-decay groups) and learning-rate schedules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

VALID_SCHEDULES: tuple[str, ...] = ("cosine", "constant", "linear")
NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset({"bias"})


def unique_params(modules: Iterable[nn.Module], *, requires_grad: bool = True) -> list[nn.Parameter]:
    """Return deduplicated parameters in deterministic traversal order (safe with shared sub-modules)."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for param in module.parameters():
            pid = id(param)
            if pid in seen or (requires_grad and not param.requires_grad):
                continue
            seen.add(pid)
            params.append(param)
    return params


def split_decay_params(
    modules: Iterable[nn.Module],
    *,
    seen: set[int] | None = None,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition module parameters into ``(decay, no_decay)``.

    Weight decay applies only to multi-dimensional weight matrices/embeddings.
    Scalars, 1-D gains/biases, and named ``bias`` leaves receive zero weight decay.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    visited = seen if seen is not None else set()
    for module in modules:
        for name, param in module.named_parameters():
            pid = id(param)
            if pid in visited or not param.requires_grad:
                continue
            visited.add(pid)
            leaf = name.rsplit(".", 1)[-1]
            if param.ndim < 2 or leaf in NO_DECAY_LEAF_NAMES:
                no_decay.append(param)
            else:
                decay.append(param)
    return decay, no_decay


def make_grouped_optimizer(
    named_modules: Mapping[str, nn.Module],
    lrs: Mapping[str, float],
    *,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build AdamW with per-module-group ``base_lr`` and separate decay/no-decay parameter groups."""
    groups: list[dict[str, Any]] = []
    seen: set[int] = set()
    for name, module in named_modules.items():
        base_lr = float(lrs[name])
        decay, no_decay = split_decay_params((module,), seen=seen)
        if decay:
            groups.append(
                {
                    "group": name,
                    "params": decay,
                    "lr": base_lr,
                    "base_lr": base_lr,
                    "weight_decay": weight_decay,
                    "decay": True,
                }
            )
        if no_decay:
            groups.append(
                {
                    "group": name,
                    "params": no_decay,
                    "lr": base_lr,
                    "base_lr": base_lr,
                    "weight_decay": 0.0,
                    "decay": False,
                }
            )
    return torch.optim.AdamW(groups, betas=betas)


def apply_optimizer_hparams(
    optimizer: torch.optim.Optimizer,
    *,
    lrs: Mapping[str, float] | None = None,
    weight_decay: float | None = None,
) -> None:
    """Refresh ``base_lr``/``lr`` and ``weight_decay`` (preserving ``decay=False`` at 0.0)."""
    for group in optimizer.param_groups:
        if lrs is not None and "group" in group and group["group"] in lrs:
            base = float(lrs[group["group"]])
            group["base_lr"] = base
            group["lr"] = base
        if weight_decay is not None:
            group["weight_decay"] = weight_decay if group.get("decay", True) else 0.0


def load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved_state: dict[str, Any],
    *,
    lrs: Mapping[str, float] | None = None,
    weight_decay: float | None = None,
) -> None:
    """Load AdamW state and apply current config ``lrs`` and ``weight_decay``."""
    optimizer.load_state_dict(saved_state)
    apply_optimizer_hparams(optimizer, lrs=lrs, weight_decay=weight_decay)


def lr_scale(config: Any, step: int) -> float:
    """Normalized LR multiplier in ``[0, 1]`` for linear warmup + ``cosine``/``constant``/``linear`` schedule."""
    schedule = getattr(config, "schedule", None) or "cosine"
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"unknown LR schedule {schedule!r}; expected one of {VALID_SCHEDULES}")
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return (step + 1) / config.warmup_steps
    if schedule == "constant":
        return 1.0
    span = max(config.run.steps - config.warmup_steps, 1)
    progress = min(max((step - config.warmup_steps) / span, 0.0), 1.0)
    if schedule == "linear":
        return 1.0 - (1.0 - config.min_lr_ratio) * progress
    return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr_scale(optimizer: torch.optim.Optimizer, scale: float) -> None:
    """Apply scalar schedule multiplier to every param group's ``base_lr``."""
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * scale
