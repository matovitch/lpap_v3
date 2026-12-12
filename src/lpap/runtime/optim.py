"""AdamW optimizer and learning-rate schedules (cosine, constant/WSD-stable, linear cooldown)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

VALID_SCHEDULES: tuple[str, ...] = ("cosine", "constant", "linear")


def make_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    lr: float,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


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
