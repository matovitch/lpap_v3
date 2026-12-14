"""AdamW optimizer (decay / no-decay param groups) and learning-rate schedules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import nn

VALID_SCHEDULES: tuple[str, ...] = ("cosine", "constant", "linear")
NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset({"bias", "mu0", "log_sig0"})


def split_decay_params(modules: Iterable[nn.Module]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition module parameters into ``(decay, no_decay)``.

    Weight decay applies only to multi-dimensional weight matrices/embeddings.
    Scalars, 1-D gains/biases, 2-D ``probe_head.bias``, and Gaussian prior
    parameters (``mu0``, ``log_sig0``, ``log_tau``, ``evict_scale``, ``log_temp``)
    receive zero weight decay.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for name, param in module.named_parameters():
            pid = id(param)
            if pid in seen or not param.requires_grad:
                continue
            seen.add(pid)
            leaf = name.rsplit(".", 1)[-1]
            if param.ndim < 2 or leaf in NO_DECAY_LEAF_NAMES:
                no_decay.append(param)
            else:
                decay.append(param)
    return decay, no_decay


def make_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def make_grouped_optimizer(
    modules: Sequence[nn.Module],
    *,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build AdamW with separate decay and no-decay parameter groups."""
    decay, no_decay = split_decay_params(modules)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "decay": True})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "decay": False})
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def apply_weight_decay(optimizer: torch.optim.Optimizer, weight_decay: float) -> None:
    """Update ``weight_decay`` while preserving ``decay=False`` groups at ``0.0``."""
    for group in optimizer.param_groups:
        group["weight_decay"] = weight_decay if group.get("decay", True) else 0.0


def load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved_state: dict[str, Any],
    *,
    legacy_param_order: Sequence[nn.Parameter],
    lr: float | None = None,
    weight_decay: float | None = None,
) -> None:
    """Load AdamW state, transparently migrating legacy 1-group checkpoints into 2-group optimizers."""
    saved_groups = saved_state.get("param_groups", [])
    if len(saved_groups) == 1 and len(optimizer.param_groups) == 2:
        old_param_ids = saved_groups[0]["params"]
        if len(old_param_ids) == len(legacy_param_order):
            old_index_by_id = {id(p): old_param_ids[i] for i, p in enumerate(legacy_param_order)}
            old_state = saved_state.get("state", {})
            new_state: dict[int, Any] = {}
            new_groups: list[dict[str, Any]] = []
            base_group = {k: v for k, v in saved_groups[0].items() if k not in ("params", "weight_decay", "decay")}
            next_idx = 0
            for group in optimizer.param_groups:
                is_decay = bool(group.get("decay", True))
                group_indices: list[int] = []
                for param in group["params"]:
                    old_key = old_index_by_id[id(param)]
                    if old_key in old_state:
                        new_state[next_idx] = old_state[old_key]
                    group_indices.append(next_idx)
                    next_idx += 1
                new_groups.append(
                    {
                        **base_group,
                        "params": group_indices,
                        "weight_decay": group["weight_decay"] if is_decay else 0.0,
                        "decay": is_decay,
                    }
                )
            saved_state = {"state": new_state, "param_groups": new_groups}

    optimizer.load_state_dict(saved_state)
    if lr is not None:
        for group in optimizer.param_groups:
            group["lr"] = lr
    if weight_decay is not None:
        apply_weight_decay(optimizer, weight_decay)


def learning_rate(config: Any, step: int) -> float:
    """Linear warmup over ``warmup_steps``, then ``cosine``, ``constant``, or ``linear`` schedule.

    - ``cosine`` (fallback when ``config.schedule`` is omitted): cosine decay from ``learning_rate`` to ``learning_rate * min_lr_ratio``.
    - ``constant``: WSD stable phase — holds ``learning_rate`` constant after warmup across resumes.
    - ``linear``: WSD cooldown phase — linear decay from ``learning_rate`` to ``learning_rate * min_lr_ratio``.
    """
    schedule = getattr(config, "schedule", None) or "cosine"
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"unknown LR schedule {schedule!r}; expected one of {VALID_SCHEDULES}")
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if schedule == "constant":
        return config.learning_rate
    span = max(config.run.steps - config.warmup_steps, 1)
    progress = min(max((step - config.warmup_steps) / span, 0.0), 1.0)
    if schedule == "linear":
        ratio = 1.0 - (1.0 - config.min_lr_ratio) * progress
    else:
        ratio = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.learning_rate * ratio
