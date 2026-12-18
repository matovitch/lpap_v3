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


def soft_lpap_ce(class_logits: torch.Tensor, code: ExactCode) -> torch.Tensor:
    """Unweighted NLL of exact LPAP local classes under SoftLPAP log-probs."""
    return F.cross_entropy(class_logits.float().flatten(0, -2), code.local_classes.flatten())


def signal_mse(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (reconstruction.float() - target.float()).square().mean()


def normalized_entropy(counts: Float[torch.Tensor, " n"]) -> torch.Tensor:
    """Entropy of ``counts / Σ counts`` over ``log n``: 1 = uniform, 0 = a single site."""
    share = counts.float() / counts.float().sum().clamp_min(WEIGHT_EPS)
    return -(share * share.clamp_min(WEIGHT_EPS).log()).sum() / math.log(share.numel())


def kept_energy_share(amplitudes: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Mean fraction of total L2 energy retained by ``amplitudes``."""
    kept = amplitudes.detach().float().square().sum(dim=-1)
    total = energy.detach().float().square().sum(dim=-1).clamp_min(WEIGHT_EPS)
    return (kept / total).mean()


def support_entropy(code: ExactCode, value_count: int) -> torch.Tensor:
    counts = torch.bincount(code.sources.detach().flatten(), minlength=value_count)
    return normalized_entropy(counts)


def energy_eff_dim(energy: Float[torch.Tensor, "batch n"]) -> torch.Tensor:
    """Coordinate-variance participation ratio ``(Σ var_i)^2 / Σ var_i^2`` (collapse canary)."""
    var = energy.detach().float().var(dim=0, unbiased=False)
    return var.sum().square() / var.square().sum().clamp_min(WEIGHT_EPS)


def dib_entropy_bits(code: ExactCode, k_max: int) -> torch.Tensor:
    """Empirical Shannon entropy ``H(dib)`` in bits over the batch (``0 .. log2(k_max)``)."""
    counts = torch.bincount(code.dibs.detach().flatten(), minlength=k_max).float()
    share = counts / counts.sum().clamp_min(WEIGHT_EPS)
    return -(share * share.clamp_min(WEIGHT_EPS).log2()).sum()


def soft_dib_entropy_bits(
    class_logits: Float[torch.Tensor, "batch c classes"],
    k_max: int,
    probe_count: int,
) -> torch.Tensor:
    """Differentiable ``H(dib)`` from SoftLPAP class log-probs (``0 .. log2(k_max)``).

    Softmaxes over local classes, marginalizes probes into a soft dib distribution
    per bucket, then averages over the batch to match ``dib_entropy_bits``.
    """
    soft = torch.softmax(class_logits.float(), dim=-1)
    soft_dib = soft.unflatten(-1, (k_max, probe_count)).sum(-1)
    share = soft_dib.flatten(0, 1).mean(0)
    return -(share * share.clamp_min(WEIGHT_EPS).log2()).sum()
