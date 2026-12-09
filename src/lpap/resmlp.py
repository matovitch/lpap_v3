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

    Modes (mutually exclusive):
    - default (``projected=False, zero_output_head=False``, used by ``restorer``):
      same-space residual ``x + blocks(x)`` (starts as exact identity; requires ``d_in == d_model``).
    - ``projected=True`` (used by ``energizer``, ``renderer``, ``lift_0``):
      cross-space transform ``out_proj(blocks(in_proj(x)))`` with orthogonal ``in_proj``/``out_proj``
      and zero biases (no fixed ``+I`` skip between pixel space and energy space; pair with
      ``tie_orthogonal_init`` for an exact step-0 round-trip identity ``decoder(encoder(x)) == x``).
    - ``zero_output_head=True`` (used by ``delta_1..delta_{R-1}``):
      ``Linear(d_in → d_model)`` + blocks + ``LayerNorm → Linear_0(d_model → d_model)`` with no raw skip,
      so output is exact ``0`` at step 0 while gradients flow immediately into the head.
    """

    def __init__(
        self,
        d_model: int,
        block_count: int,
        d_ff: int,
        *,
        d_in: int | None = None,
        projected: bool = False,
        zero_output_head: bool = False,
    ) -> None:
        super().__init__()
        if block_count < 0:
            raise ValueError(f"block_count must be non-negative, got {block_count}")
        if projected and zero_output_head:
            raise ValueError("projected and zero_output_head are mutually exclusive")
        input_dim = d_model if d_in is None else d_in
        if not projected and not zero_output_head and input_dim != d_model:
            raise ValueError(f"identity-skip ResMLP requires d_in == d_model, got d_in={input_dim}, d_model={d_model}")
        self.d_in = input_dim
        self.d_model = d_model
        self.projected = projected
        self.zero_output_head = zero_output_head
        if projected:
            self.in_proj: nn.Linear | None = nn.Linear(input_dim, d_model)
            self.out_proj: nn.Linear | None = nn.Linear(d_model, d_model)
            nn.init.orthogonal_(self.in_proj.weight)
            nn.init.zeros_(self.in_proj.bias)
            nn.init.orthogonal_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            self.in_proj = None
            self.out_proj = None
        self.input_proj = nn.Linear(input_dim, d_model) if zero_output_head else None
        self.blocks = nn.ModuleList(PreNormResMLPBlock(d_model, d_ff) for _ in range(block_count))
        if zero_output_head:
            self.out_norm: nn.Module | None = nn.LayerNorm(d_model)
            self.out_head: nn.Linear | None = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)
        else:
            self.out_norm = None
            self.out_head = None

    def forward(self, x: Float[torch.Tensor, "batch d_in"]) -> Float[torch.Tensor, "batch d"]:
        if self.in_proj is not None and self.out_proj is not None:
            hidden = self.in_proj(x).float()
            for block in self.blocks:
                hidden = block(hidden)
            return self.out_proj(hidden).float()
        hidden = self.input_proj(x).float() if self.input_proj is not None else x.float()
        for block in self.blocks:
            hidden = block(hidden)
        if self.out_norm is not None and self.out_head is not None:
            return self.out_head(self.out_norm(hidden)).float()
        return hidden


@torch.no_grad()
def tie_orthogonal_init(encoder: ResMLP, decoder: ResMLP, *, seed: int | None = None) -> None:
    """Initialize a projected ``(encoder, decoder)`` pair to matched orthogonal inverses.

    Sets ``encoder.in_proj = Q1``, ``encoder.out_proj = Q2``, ``decoder.in_proj = Q2^T``, and
    ``decoder.out_proj = Q1^T`` with zero biases. With zero-init block ``fc2``, ``decoder(encoder(x)) == x``
    at step 0 (up to fp32 rounding) while every slot starts fully delocalized.
    """
    if not encoder.projected or not decoder.projected:
        raise ValueError("tie_orthogonal_init requires projected=True on both encoder and decoder")
    if encoder.in_proj is None or encoder.out_proj is None or decoder.in_proj is None or decoder.out_proj is None:
        raise ValueError("projected ResMLP missing in_proj/out_proj")
    if not (encoder.d_in == encoder.d_model == decoder.d_in == decoder.d_model):
        raise ValueError(
            "tie_orthogonal_init requires square matching dimensions, got "
            f"encoder=({encoder.d_in}->{encoder.d_model}), decoder=({decoder.d_in}->{decoder.d_model})"
        )
    d = encoder.d_model
    gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    q1 = torch.empty((d, d), dtype=torch.float32)
    q2 = torch.empty((d, d), dtype=torch.float32)
    nn.init.orthogonal_(q1, generator=gen)
    nn.init.orthogonal_(q2, generator=gen)

    encoder.in_proj.weight.copy_(q1.to(device=encoder.in_proj.weight.device, dtype=encoder.in_proj.weight.dtype))
    encoder.out_proj.weight.copy_(q2.to(device=encoder.out_proj.weight.device, dtype=encoder.out_proj.weight.dtype))
    decoder.in_proj.weight.copy_(q2.T.to(device=decoder.in_proj.weight.device, dtype=decoder.in_proj.weight.dtype))
    decoder.out_proj.weight.copy_(q1.T.to(device=decoder.out_proj.weight.device, dtype=decoder.out_proj.weight.dtype))
    for proj in (encoder.in_proj, encoder.out_proj, decoder.in_proj, decoder.out_proj):
        if proj.bias is not None:
            proj.bias.zero_()


@torch.no_grad()
def tie_pca_orthogonal_init(
    encoder: ResMLP,
    decoder: ResMLP,
    *,
    mean: Float[torch.Tensor, " d"],
    components: Float[torch.Tensor, "d d"],
    seed: int | None = None,
    rotate_hidden: bool = True,
) -> torch.Tensor:
    """Initialize a projected ``(encoder, decoder)`` pair to a randomly permuted centered PCA basis.

    Draws a random column permutation ``perm`` of ``components`` (``V = U[:, perm]``):

    - ``rotate_hidden=True`` (default): draws an independent orthogonal hidden rotation ``R`` and sets
      ``encoder.in_proj = (R, -R @ mean)``, ``encoder.out_proj = (V^T @ R^T, 0)``,
      ``decoder.in_proj = (R @ V, 0)``, ``decoder.out_proj = (R^T, mean)`` (isotropic hidden space).
    - ``rotate_hidden=False``: keeps the internal blocks directly in ordered PCA coordinates via
      ``encoder.in_proj = (U^T, -U^T @ mean)``, ``encoder.out_proj = (P, 0)``,
      ``decoder.in_proj = (P^T, 0)``, ``decoder.out_proj = (U, mean)``.

    In both modes, with zero-init block ``fc2``, ``encoder(x) == ((x - mean) @ components)[:, perm]`` and
    ``decoder(encoder(x)) == x`` at step 0 (up to fp32 rounding). Returns ``perm`` (on CPU).
    """
    if not encoder.projected or not decoder.projected:
        raise ValueError("tie_pca_orthogonal_init requires projected=True on both encoder and decoder")
    if encoder.in_proj is None or encoder.out_proj is None or decoder.in_proj is None or decoder.out_proj is None:
        raise ValueError("projected ResMLP missing in_proj/out_proj")
    if not (encoder.d_in == encoder.d_model == decoder.d_in == decoder.d_model):
        raise ValueError(
            "tie_pca_orthogonal_init requires square matching dimensions, got "
            f"encoder=({encoder.d_in}->{encoder.d_model}), decoder=({decoder.d_in}->{decoder.d_model})"
        )
    d = encoder.d_model
    mu = mean.detach().to(device="cpu", dtype=torch.float32)
    u = components.detach().to(device="cpu", dtype=torch.float32)
    if mu.shape != (d,):
        raise ValueError(f"expected mean shape {(d,)}, got {tuple(mu.shape)}")
    if u.shape != (d, d):
        raise ValueError(f"expected components shape {(d, d)}, got {tuple(u.shape)}")

    gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    perm = torch.randperm(d, generator=gen)
    if rotate_hidden:
        v = u[:, perm]
        enc_in = torch.empty((d, d), dtype=torch.float32)
        nn.init.orthogonal_(enc_in, generator=gen)
        enc_out = v.T @ enc_in.T
    else:
        enc_in = u.T
        enc_out = torch.zeros((d, d), dtype=torch.float32)
        enc_out[torch.arange(d), perm] = 1.0
    enc_in_bias = -(enc_in @ mu)

    encoder.in_proj.weight.copy_(enc_in.to(device=encoder.in_proj.weight.device, dtype=encoder.in_proj.weight.dtype))
    encoder.out_proj.weight.copy_(
        enc_out.to(device=encoder.out_proj.weight.device, dtype=encoder.out_proj.weight.dtype)
    )
    decoder.in_proj.weight.copy_(enc_out.T.to(device=decoder.in_proj.weight.device, dtype=decoder.in_proj.weight.dtype))
    decoder.out_proj.weight.copy_(
        enc_in.T.to(device=decoder.out_proj.weight.device, dtype=decoder.out_proj.weight.dtype)
    )
    if encoder.in_proj.bias is not None:
        encoder.in_proj.bias.copy_(enc_in_bias.to(device=encoder.in_proj.bias.device, dtype=encoder.in_proj.bias.dtype))
    if encoder.out_proj.bias is not None:
        encoder.out_proj.bias.zero_()
    if decoder.in_proj.bias is not None:
        decoder.in_proj.bias.zero_()
    if decoder.out_proj.bias is not None:
        decoder.out_proj.bias.copy_(mu.to(device=decoder.out_proj.bias.device, dtype=decoder.out_proj.bias.dtype))
    return perm


class LifterStack(nn.Module):
    """Causally conditioned additive lifter stack over ``d_model``-dim image residuals.

    ``e_0 = lift_0(r_0)`` (projected cross-space ResMLP) and
    ``e_k = e_{k-1} + delta_k([e_{k-1}, r_k])`` for ``k >= 1`` (``d_in = 2 * d_model``,
    ``zero_output_head=True``), with live gradients through ``e_{k-1}``. Preserves strict
    causality while allowing each delta lifter to see occupied slots in ``e_{k-1}``, and
    starts with all prefixes equal to ``lift_0(r_0)`` at step 0.
    """

    def __init__(
        self,
        pair_names: Sequence[str],
        block_counts: Sequence[int],
        d_model: int,
        d_ff: int,
        *,
        base_projected: bool = True,
    ) -> None:
        super().__init__()
        if len(pair_names) != len(block_counts) or not pair_names:
            raise ValueError("pair_names and block_counts must have equal positive length")
        self.pair_names = tuple(pair_names)
        modules: dict[str, nn.Module] = {}
        for idx, (name, blocks) in enumerate(zip(pair_names, block_counts, strict=True)):
            modules[name] = ResMLP(
                d_model,
                blocks,
                d_ff,
                d_in=d_model if idx == 0 else 2 * d_model,
                projected=(idx == 0 and base_projected),
                zero_output_head=(idx > 0),
            )
        self.lifters = nn.ModuleDict(modules)

    @property
    def base_lifter(self) -> ResMLP:
        lifter = self.lifters[self.pair_names[0]]
        assert isinstance(lifter, ResMLP)
        return lifter

    def forward(self, residuals: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if len(residuals) != len(self.pair_names):
            raise ValueError(f"expected {len(self.pair_names)} residuals, got {len(residuals)}")
        prefixes: list[torch.Tensor] = []
        running: torch.Tensor | None = None
        for name, residual in zip(self.pair_names, residuals, strict=True):
            if running is None:
                running = self.lifters[name](residual)
            else:
                delta = self.lifters[name](torch.cat((running, residual), dim=-1))
                running = running + delta
            prefixes.append(running)
        return tuple(prefixes)
