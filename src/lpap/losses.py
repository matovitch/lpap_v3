"""Losses and diagnostics for LPAP v3."""

from __future__ import annotations

import math

import torch
from jaxtyping import Float
from torch.nn import functional as F

from lpap.lpap import ExactCode

WEIGHT_EPS = 1e-12


def accuracies(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain and weighted argmax accuracy, detached."""
    hit = logits.detach().argmax(-1).eq(labels).float()
    weights = weights.detach().float()
    return hit.mean(), (weights * hit).sum() / weights.sum().clamp_min(WEIGHT_EPS)


def probe_ce(probe_logits: torch.Tensor, code: ExactCode) -> torch.Tensor:
    """Unweighted (L0) fp32 cross-entropy for resolver probe prediction."""
    return F.cross_entropy(probe_logits.float().flatten(0, -2), code.probes.flatten())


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
