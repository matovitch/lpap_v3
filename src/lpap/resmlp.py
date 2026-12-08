"""Direct Pre-Norm ResMLPs and the Phase 2 tapered additive lifter stack."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float
from torch import nn


class PreNormResMLPBlock(nn.Module):
    """``h + Linear_0(GELU(Linear(LayerNorm(h))))`` with zero-init output projection."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, hidden: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        return hidden.float() + self.fc2(self.act(self.fc1(self.norm(hidden)))).float()


class ResMLP(nn.Module):
    """Layout-agnostic Pre-Norm ResMLP over ``d_model``-dim vectors.

    Modes:
    - ``zero_output_head=False`` (``lift_0``, ``restorer``, ``renderer``, ``energizer``):
      direct identity skip across blocks (starts as exact identity at step 0).
    - ``zero_output_head=True`` (``delta_1..delta_{R-1}``):
      input projection + blocks + ``LayerNorm → Linear_0(d_model → d_model)`` with no raw skip,
      so output is exact ``0`` at step 0 while gradients flow immediately into the head.
    """

    def __init__(
        self,
        d_model: int,
        block_count: int,
        d_ff: int,
        *,
        zero_output_head: bool = False,
    ) -> None:
        super().__init__()
        if block_count < 0:
            raise ValueError(f"block_count must be non-negative, got {block_count}")
        self.d_model = d_model
        self.zero_output_head = zero_output_head
        self.input_proj = nn.Linear(d_model, d_model) if zero_output_head else None
        self.blocks = nn.ModuleList(PreNormResMLPBlock(d_model, d_ff) for _ in range(block_count))
        if zero_output_head:
            self.out_norm: nn.Module | None = nn.LayerNorm(d_model)
            self.out_head: nn.Linear | None = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)
        else:
            self.out_norm = None
            self.out_head = None

    def forward(self, x: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        hidden = self.input_proj(x).float() if self.input_proj is not None else x.float()
        for block in self.blocks:
            hidden = block(hidden)
        if self.out_norm is not None and self.out_head is not None:
            return self.out_head(self.out_norm(hidden)).float()
        return hidden


class LifterStack(nn.Module):
    """Additive lifter stack over ``d_model``-dim image residuals producing cumulative prefix energies.

    ``e_0 = lift_0(r_0)`` (exact-identity skip at step 0) and ``e_k = e_{k-1} + delta_k(r_k)``
    for ``k >= 1`` (``zero_output_head=True``), so at step 0 all prefixes equal ``r_0``.
    """

    def __init__(
        self,
        pair_names: Sequence[str],
        block_counts: Sequence[int],
        d_model: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        if len(pair_names) != len(block_counts) or not pair_names:
            raise ValueError("pair_names and block_counts must have equal positive length")
        self.pair_names = tuple(pair_names)
        modules: dict[str, nn.Module] = {}
        for idx, (name, blocks) in enumerate(zip(pair_names, block_counts, strict=True)):
            modules[name] = ResMLP(d_model, blocks, d_ff, zero_output_head=(idx > 0))
        self.lifters = nn.ModuleDict(modules)

    def forward(self, residuals: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if len(residuals) != len(self.pair_names):
            raise ValueError(f"expected {len(self.pair_names)} residuals, got {len(residuals)}")
        prefixes: list[torch.Tensor] = []
        running: torch.Tensor | None = None
        for name, residual in zip(self.pair_names, residuals, strict=True):
            out = self.lifters[name](residual)
            running = out if running is None else running + out
            prefixes.append(running)
        return tuple(prefixes)
