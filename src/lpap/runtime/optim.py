"""Optimizers and WSD/cosine learning-rate schedule."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from schedulefree import AdamWScheduleFree

OPTIMIZERS = ("adamw", "schedulefree")


def make_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    kind: str,
    lr: float,
    warmup_steps: int,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    if kind not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {kind!r}; expected one of {OPTIMIZERS}")
    if kind == "schedulefree":
        return AdamWScheduleFree(params, lr=lr, warmup_steps=warmup_steps, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def learning_rate(config: Any, step: int) -> float:
    """Linear warmup, optional constant plateau until ``decay_start_step``, then cosine to ``min_lr_ratio``."""
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    decay_start = getattr(config, "decay_start_step", None)
    start = config.warmup_steps if decay_start is None else max(config.warmup_steps, decay_start)
    if step < start:
        return config.learning_rate
    span = max(config.run.steps - start, 1)
    progress = min((step - start) / span, 1.0)
    ratio = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.learning_rate * ratio
