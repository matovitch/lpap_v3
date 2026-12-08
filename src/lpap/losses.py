"""Losses and diagnostics for LPAP v3."""

from __future__ import annotations

import math

import torch
from jaxtyping import Float, Int
from torch.nn import functional as F

from lpap.lpap import ExactCode

WEIGHT_EPS = 1e-12


def weighted_ce(
    logits: Float[torch.Tensor, "batch c classes"],
    labels: Int[torch.Tensor, "batch c"],
    weights: Float[torch.Tensor, "batch c"],
) -> torch.Tensor:
    """``Σ w·CE / max(Σ w, ε)`` over the batch, weights detached, CE in fp32."""
    weights = weights.detach().float()
    ce = F.cross_entropy(logits.float().flatten(0, -2), labels.flatten(), reduction="none")
    return (weights.flatten() * ce).sum() / weights.sum().clamp_min(WEIGHT_EPS)


def accuracies(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain and weighted argmax accuracy, detached."""
    hit = logits.detach().argmax(-1).eq(labels).float()
    weights = weights.detach().float()
    return hit.mean(), (weights * hit).sum() / weights.sum().clamp_min(WEIGHT_EPS)


def amplitude_weights(code: ExactCode, *, power: float = 2.0) -> torch.Tensor:
    """Per-bucket CE weights ``|a|^power`` (``a²`` when ``power=2``, ``|a|`` when ``power=1``)."""
    if power == 2.0:
        return code.amplitudes.square()
    if power == 1.0:
        return code.amplitudes.abs()
    return code.amplitudes.abs().pow(power)


def surrogate_ce(logits: torch.Tensor, code: ExactCode, *, power: float = 2.0) -> torch.Tensor:
    return weighted_ce(logits, code.local_classes, amplitude_weights(code, power=power))


def probe_ce(probe_logits: torch.Tensor, code: ExactCode, *, power: float = 2.0) -> torch.Tensor:
    return weighted_ce(probe_logits, code.probes, amplitude_weights(code, power=power))


def signal_l2(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (reconstruction.float() - target.float()).square().mean()


def normalized_entropy(counts: Float[torch.Tensor, " n"]) -> torch.Tensor:
    """Entropy of ``counts / Σ counts`` over ``log n``: 1 = uniform, 0 = a single site."""
    share = counts.float() / counts.float().sum().clamp_min(WEIGHT_EPS)
    return -(share * share.clamp_min(WEIGHT_EPS).log()).sum() / math.log(share.numel())


def dib_entropy_bits(code: ExactCode, k_max: int) -> torch.Tensor:
    """Empirical Shannon entropy ``H(dib)`` in bits over the batch (``0 .. log2(k_max)``)."""
    counts = torch.bincount(code.dibs.detach().flatten(), minlength=k_max).float()
    share = counts / counts.sum().clamp_min(WEIGHT_EPS)
    return -(share * share.clamp_min(WEIGHT_EPS).log2()).sum()
