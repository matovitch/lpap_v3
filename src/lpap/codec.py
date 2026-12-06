"""Gradient routing between energy, surrogate, resolver and decoded energy (FOUNDATION §3).

Every forward value here equals the exact LPAP code. Only the backward
differs from plain autograd, through straight-through terms of the form
``hard + (soft - soft.detach())``, whose forward contribution is exactly zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from lpap.geometry import PairGeometry
from lpap.lpap import ExactCode


@dataclass(frozen=True)
class ResolverInputs:
    amplitudes: Float[torch.Tensor, "batch c"]
    dib_weights: Float[torch.Tensor, "batch c k"]
    dibs: Int[torch.Tensor, "batch c"]

    def detach(self) -> ResolverInputs:
        return ResolverInputs(self.amplitudes.detach(), self.dib_weights.detach(), self.dibs)


def visible_candidates(tokens: Float[torch.Tensor, "batch c p"], k_max: int) -> Float[torch.Tensor, "batch c classes"]:
    """``V[b, d·P + p] = tokens[(b - d) mod C, p]``."""
    rolled = torch.stack([torch.roll(tokens, shifts=dib, dims=-2) for dib in range(k_max)], dim=-2)
    return rolled.flatten(-2)


def frozen_call(module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
    """``module(*args)`` with inputs live and params detached: gradients pass through without updating it."""
    params = {name: param.detach() for name, param in module.named_parameters()}
    buffers = dict(module.named_buffers())
    return functional_call(module, (params, buffers), args)


def surrogate_through(surrogate: nn.Module, tokens: Float[torch.Tensor, "batch c p"]) -> torch.Tensor:
    """Frontend call (§3.4): tokens live, surrogate params detached."""
    return frozen_call(surrogate, tokens)


def resolver_through(resolver: nn.Module, inputs: ResolverInputs) -> torch.Tensor:
    """Live reconstruction call (§3.4): resolver inputs live, resolver params detached."""
    return frozen_call(resolver, inputs.amplitudes, inputs.dib_weights)


def frontend(
    tokens: Float[torch.Tensor, "batch c p"],
    code: ExactCode,
    geometry: PairGeometry,
    logits: Float[torch.Tensor, "batch c classes"] | None = None,
) -> ResolverInputs:
    """Exact code as resolver inputs (§3.2), kept in fp32.

    Forward: ``a = e[i*]``, ``w = one_hot(d*)``. ``a`` always has its direct
    gradient at the winning coordinate. With ``logits``, ``a`` and ``w`` also
    carry the categorical straight-through gradient into the logits.
    """
    tokens_f = tokens.float()
    choice = F.one_hot(code.local_classes, geometry.class_count).float()
    if logits is not None:
        soft = torch.softmax(logits.float(), dim=-1)
        choice = choice + (soft - soft.detach())
    amplitudes = (choice * visible_candidates(tokens_f, geometry.k_max)).sum(-1)
    dib_weights = choice.unflatten(-1, (geometry.k_max, geometry.probe_count)).sum(-1)
    return ResolverInputs(amplitudes, dib_weights, code.dibs)


def decoded_energy(
    inputs: ResolverInputs,
    probe_logits: Float[torch.Tensor, "batch c p"],
    geometry: PairGeometry,
) -> Float[torch.Tensor, "batch n"]:
    """Soft scatter over the resolver's probe distribution (§3.3), computed in fp32.

    Forward scatters ``a_b · softmax(ℓ_b)_p`` to ``s(b, d*_b, p)`` (exact expectation
    under the resolver posterior). Backward is plain autograd through ``a``, ``ℓ``, and ``w``.
    """
    amplitudes = inputs.amplitudes.float()
    batch = amplitudes.shape[0]
    probe_probs = torch.softmax(probe_logits.float(), dim=-1)
    mass = inputs.dib_weights.float().unsqueeze(-1) * probe_probs.unsqueeze(-2) * amplitudes[:, :, None, None]
    sites = geometry.candidate_sources().flatten().expand(batch, -1)
    return amplitudes.new_zeros(batch, geometry.value_count).scatter_add(1, sites, mass.flatten(1))
