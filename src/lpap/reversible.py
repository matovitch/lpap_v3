"""Exact invertible transform (Orthogonal-Mixed Additive Coupling) for LPAP."""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import nn

MixMatrices = tuple[torch.Tensor, tuple[torch.Tensor, ...]]


class OrthogonalMix(nn.Module):
    """Exact orthogonal linear layer ``Q = Q_0 exp(W - W^T)`` (or fixed ``Q_0``).

    - Starts at ``Q = Q_0`` (step-0 orthogonal delocalization, ``Q^T Q = I``).
    - ``forward`` computes ``x @ Q^T``; ``inverse`` computes ``y @ Q``.
    - Always runs in fp32 so forward/inverse round-trip error stays at ``~1e-6``.
    """

    q0: torch.Tensor

    def __init__(self, d_model: int, *, learnable: bool = True) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.d_model = d_model
        self.learnable = learnable
        q0 = torch.empty((d_model, d_model), dtype=torch.float32)
        nn.init.orthogonal_(q0)
        self.register_buffer("q0", q0)
        if learnable:
            self.skew_param: nn.Parameter | None = nn.Parameter(torch.zeros((d_model, d_model), dtype=torch.float32))
        else:
            self.register_parameter("skew_param", None)

    def matrix(self) -> Float[torch.Tensor, "d d"]:
        """Materialize the exact fp32 orthogonal matrix ``Q``."""
        with torch.amp.autocast(device_type=self.q0.device.type, enabled=False):
            q0 = self.q0.float()
            if self.skew_param is None:
                return q0
            w = self.skew_param.float()
            skew = w - w.transpose(-2, -1)
            return q0 @ torch.linalg.matrix_exp(skew)

    def forward(
        self,
        x: Float[torch.Tensor, "batch d"],
        *,
        q: Float[torch.Tensor, "d d"] | None = None,
    ) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            mat = self.matrix() if q is None else q.float()
            return x.float() @ mat.transpose(-2, -1)

    def inverse(
        self,
        y: Float[torch.Tensor, "batch d"],
        *,
        q: Float[torch.Tensor, "d d"] | None = None,
    ) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            mat = self.matrix() if q is None else q.float()
            return y.float() @ mat


class _ZeroInitMLP(nn.Module):
    """Pre-Norm GELU MLP with zero-init output projection (exact zero at step 0)."""

    def __init__(self, d_in: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_in)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Float[torch.Tensor, "batch half"]) -> Float[torch.Tensor, "batch half"]:
        return self.fc2(self.act(self.fc1(self.norm(x))))


class AdditiveCouplingPair(nn.Module):
    """Volume-preserving nonlinear lifting pair with exact algebraic inverse.

    Forward:
        ``y_a = x_a + F(x_b)``
        ``y_b = x_b + G(y_a)``
    Inverse:
        ``x_b = y_b - G(y_a)``
        ``x_a = y_a - F(x_b)``
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")
        half = d_model // 2
        self.f = _ZeroInitMLP(half, d_ff)
        self.g = _ZeroInitMLP(half, d_ff)

    def forward(self, x: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xa, xb = x.float().chunk(2, dim=-1)
            ya = xa + self.f(xb)
            yb = xb + self.g(ya)
            return torch.cat((ya, yb), dim=-1)

    def inverse(self, y: Float[torch.Tensor, "batch d"]) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            ya, yb = y.float().chunk(2, dim=-1)
            xb = yb - self.g(ya)
            xa = ya - self.f(xb)
            return torch.cat((xa, xb), dim=-1)


class ReversibleTransform(nn.Module):
    """Unified invertible energizer (``forward``) and renderer (``inverse``).

    ``T(x) = mix_L(pair_L(... mix_1(pair_1(in_mix(x))) ...)) + bias``

    - ``T^{-1}(T(x)) == x`` up to fp32 rounding (``~1e-6``) at every step.
    - Volume-preserving (``det J_T == 1`` everywhere), eliminating reciprocal
      ``energizer``/``renderer`` scale drift and lossless tracking lag.
    - ``in_mix`` and the final ``mix`` are learnable orthogonal rotations;
      interior mixes default to fixed seeded orthogonal rotations to keep
      ``matrix_exp`` overhead minimal while mixing across coupling halves.
    """

    def __init__(
        self,
        d_model: int,
        block_count: int,
        d_ff: int,
        *,
        input_offset: float = 0.5,
        learnable_interior_mix: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(f"d_model must be a positive even integer, got {d_model}")
        if block_count < 0:
            raise ValueError(f"block_count must be non-negative, got {block_count}")
        self.d_model = d_model
        self.block_count = block_count
        self.input_offset = float(input_offset)
        self.in_mix = OrthogonalMix(d_model, learnable=True)
        self.pairs = nn.ModuleList(AdditiveCouplingPair(d_model, d_ff) for _ in range(block_count))
        self.mixes = nn.ModuleList(
            OrthogonalMix(d_model, learnable=(learnable_interior_mix or i == block_count - 1))
            for i in range(block_count)
        )
        self.bias = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

    def materialize_mixes(self) -> MixMatrices:
        """Compute all orthogonal mixing matrices once per step for reuse across forward/inverse."""
        return self.in_mix.matrix(), tuple(mix.matrix() for mix in self.mixes)

    def forward(
        self,
        x: Float[torch.Tensor, "batch d"],
        *,
        mixes: MixMatrices | None = None,
    ) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_in, qs = self.materialize_mixes() if mixes is None else mixes
            h = self.in_mix(x.float() - self.input_offset, q=q_in)
            for pair, mix, q in zip(self.pairs, self.mixes, qs, strict=True):
                h = mix(pair(h), q=q)
            return h + self.bias.float()

    def inverse(
        self,
        e: Float[torch.Tensor, "batch d"],
        *,
        mixes: MixMatrices | None = None,
    ) -> Float[torch.Tensor, "batch d"]:
        with torch.amp.autocast(device_type=e.device.type, enabled=False):
            q_in, qs = self.materialize_mixes() if mixes is None else mixes
            h = e.float() - self.bias.float()
            for pair, mix, q in zip(reversed(self.pairs), reversed(self.mixes), reversed(qs), strict=True):
                h = pair.inverse(mix.inverse(h, q=q))
            return self.in_mix.inverse(h, q=q_in) + self.input_offset
