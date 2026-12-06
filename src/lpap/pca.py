"""Phase 1: frozen exact PCA teacher with bit-matched rungs and per-slice train RMS."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

RMS_EPS = 1e-12


class PCATeacher(nn.Module):
    """Frozen exact PCA over ``N``-dim signals.

    Buffers:
    - ``mean``: ``(N,)`` training mean ``μ``
    - ``components``: ``(N, N)`` orthonormal columns ``U`` ordered by descending variance
    - ``eigenvalues``: ``(N,)`` descending training variances ``λ``
    - ``slice_rms``: ``(R,)`` per-slice scalar RMS ``sqrt(mean(λ[start:end]))``

    ``rung_widths`` are cumulative bit-matched widths ``C_eff`` ending at ``N``
    (e.g. ``(148, 296, 584, 1024)``), yielding disjoint slice bounds
    ``(0, 148), (148, 296), (296, 584), (584, 1024)``.
    """

    mean: torch.Tensor
    components: torch.Tensor
    eigenvalues: torch.Tensor
    slice_rms: torch.Tensor

    def __init__(
        self,
        mean: Float[torch.Tensor, " n"],
        components: Float[torch.Tensor, "n n"],
        eigenvalues: Float[torch.Tensor, " n"],
        rung_widths: tuple[int, ...],
        slice_rms: Float[torch.Tensor, " r"] | None = None,
    ) -> None:
        super().__init__()
        value_count = mean.shape[0]
        if components.shape != (value_count, value_count):
            raise ValueError(f"expected components {(value_count, value_count)}, got {tuple(components.shape)}")
        if eigenvalues.shape != (value_count,):
            raise ValueError(f"expected eigenvalues {(value_count,)}, got {tuple(eigenvalues.shape)}")
        if not rung_widths or rung_widths[-1] != value_count:
            raise ValueError(f"rung_widths must end at value_count={value_count}, got {rung_widths}")
        if any(a <= 0 or a >= b for a, b in zip(rung_widths, rung_widths[1:], strict=False)):
            raise ValueError(f"rung_widths must be strictly increasing positive integers, got {rung_widths}")

        self.value_count = value_count
        self.rung_widths = tuple(int(w) for w in rung_widths)
        bounds: list[tuple[int, int]] = []
        start = 0
        for end in self.rung_widths:
            bounds.append((start, end))
            start = end
        self.slice_bounds = tuple(bounds)
        self.slice_widths = tuple(end - start for start, end in self.slice_bounds)

        if slice_rms is None:
            rms_vals = [eigenvalues[s:e].float().clamp_min(RMS_EPS).mean().sqrt() for s, e in self.slice_bounds]
            slice_rms = torch.stack(rms_vals)

        self.register_buffer("mean", mean.float())
        self.register_buffer("components", components.float())
        self.register_buffer("eigenvalues", eigenvalues.float())
        self.register_buffer("slice_rms", slice_rms.float())

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        batches: Iterable[Float[torch.Tensor, "batch n"]],
        rung_widths: tuple[int, ...],
    ) -> PCATeacher:
        """Fit exact PCA in float64 from streaming ``(B, N)`` batches."""
        total = 0
        sum_x: torch.Tensor | None = None
        sum_xx: torch.Tensor | None = None
        device = torch.device("cpu")
        for batch in batches:
            x = batch.detach().to(torch.float64)
            device = x.device
            if sum_x is None:
                n = x.shape[-1]
                sum_x = torch.zeros(n, device=device, dtype=torch.float64)
                sum_xx = torch.zeros(n, n, device=device, dtype=torch.float64)
            total += x.shape[0]
            sum_x += x.sum(dim=0)
            sum_xx += x.T @ x
        if total == 0 or sum_x is None or sum_xx is None:
            raise ValueError("cannot fit PCA on empty dataset")

        mean = sum_x / total
        cov = sum_xx / total - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        # Flip to descending variance and canonicalize column signs for determinism.
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)
        max_idx = evecs.abs().argmax(dim=0)
        signs = torch.where(evecs[max_idx, torch.arange(evecs.shape[1], device=device)] < 0, -1.0, 1.0)
        evecs = evecs * signs[None, :]
        return cls(mean=mean, components=evecs, eigenvalues=evals, rung_widths=rung_widths)

    @torch.no_grad()
    def project(self, signal: Float[torch.Tensor, "batch n"]) -> Float[torch.Tensor, "batch n"]:
        """Principal coordinates ``z = (x - μ) U`` ordered by descending variance."""
        return (signal.float() - self.mean) @ self.components

    @torch.no_grad()
    def slices_and_targets(
        self, signal: Float[torch.Tensor, "batch n"]
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Return RMS-normalized disjoint slices ``(z_C,)`` and raw signal-space targets ``(x_C*,)``."""
        x = signal.float()
        z = self.project(x)
        slices = tuple(
            z[:, start:end] / self.slice_rms[idx].clamp_min(RMS_EPS)
            for idx, (start, end) in enumerate(self.slice_bounds)
        )
        targets: list[torch.Tensor] = []
        for width in self.rung_widths[:-1]:
            targets.append(self.mean + z[:, :width] @ self.components[:, :width].T)
        targets.append(x)
        return slices, tuple(targets)

    def to_payload(self) -> dict[str, Any]:
        return {
            "mean": self.mean.cpu(),
            "components": self.components.cpu(),
            "eigenvalues": self.eigenvalues.cpu(),
            "slice_rms": self.slice_rms.cpu(),
            "rung_widths": self.rung_widths,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | str = "cpu") -> PCATeacher:
        return cls(
            mean=payload["mean"],
            components=payload["components"],
            eigenvalues=payload["eigenvalues"],
            rung_widths=tuple(payload["rung_widths"]),
            slice_rms=payload["slice_rms"],
        ).to(device)
