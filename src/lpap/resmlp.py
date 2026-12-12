"""Direct Pre-Norm ResMLPs and matched orthogonal initialization."""

from __future__ import annotations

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

    - ``projected=False`` (used by ``restorer``): same-space residual ``x + blocks(x)``,
      starting as exact identity.
    - ``projected=True`` (used by ``energizer``, ``renderer``): cross-space transform
      ``out_proj(blocks(in_proj(x)))`` with orthogonal projections and zero biases;
      pair with ``tie_orthogonal_init`` for exact step-0 round-trip identity.
    """

    def __init__(self, d_model: int, block_count: int, d_ff: int, *, projected: bool = False) -> None:
        super().__init__()
        if block_count < 0:
            raise ValueError(f"block_count must be non-negative, got {block_count}")
        self.d_model = d_model
        self.projected = projected
        if projected:
            self.in_proj: nn.Linear | None = nn.Linear(d_model, d_model)
            self.out_proj: nn.Linear | None = nn.Linear(d_model, d_model)
            nn.init.orthogonal_(self.in_proj.weight)
            nn.init.zeros_(self.in_proj.bias)
            nn.init.orthogonal_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            self.in_proj = None
            self.out_proj = None
        self.blocks = nn.ModuleList(PreNormResMLPBlock(d_model, d_ff) for _ in range(block_count))

    def forward(self, x: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        hidden = self.in_proj(x).float() if self.in_proj is not None else x.float()
        for block in self.blocks:
            hidden = block(hidden)
        return self.out_proj(hidden).float() if self.out_proj is not None else hidden


@torch.no_grad()
def tie_orthogonal_init(energizer: ResMLP, renderer: ResMLP, *, seed: int | None = None) -> None:
    """Initialize a projected ``(energizer, renderer)`` pair to matched orthogonal inverses.

    Sets ``energizer.in_proj = Q1``, ``energizer.out_proj = Q2``, ``renderer.in_proj = Q2^T``, and
    ``renderer.out_proj = Q1^T`` with zero biases. With zero-init block ``fc2``, ``renderer(energizer(x)) == x``
    at step 0 (up to fp32 rounding) while every slot starts fully delocalized.
    """
    if not energizer.projected or not renderer.projected:
        raise ValueError("tie_orthogonal_init requires projected=True on both energizer and renderer")
    if energizer.in_proj is None or energizer.out_proj is None or renderer.in_proj is None or renderer.out_proj is None:
        raise ValueError("projected ResMLP missing in_proj/out_proj")
    if energizer.d_model != renderer.d_model:
        raise ValueError(
            "tie_orthogonal_init requires matching dimensions, "
            f"got energizer={energizer.d_model}, renderer={renderer.d_model}"
        )
    d = energizer.d_model
    gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    q1 = torch.empty((d, d), dtype=torch.float32)
    q2 = torch.empty((d, d), dtype=torch.float32)
    nn.init.orthogonal_(q1, generator=gen)
    nn.init.orthogonal_(q2, generator=gen)

    energizer.in_proj.weight.copy_(q1.to(device=energizer.in_proj.weight.device, dtype=energizer.in_proj.weight.dtype))
    energizer.out_proj.weight.copy_(
        q2.to(device=energizer.out_proj.weight.device, dtype=energizer.out_proj.weight.dtype)
    )
    renderer.in_proj.weight.copy_(q2.T.to(device=renderer.in_proj.weight.device, dtype=renderer.in_proj.weight.dtype))
    renderer.out_proj.weight.copy_(
        q1.T.to(device=renderer.out_proj.weight.device, dtype=renderer.out_proj.weight.dtype)
    )
    for proj in (energizer.in_proj, energizer.out_proj, renderer.in_proj, renderer.out_proj):
        if proj.bias is not None:
            proj.bias.zero_()
