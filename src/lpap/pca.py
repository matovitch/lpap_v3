"""Phase 1: frozen exact PCA teacher with signal-space image residuals and per-delta train RMS."""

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
    - ``delta_rms``: ``(R - 1,)`` scalar signal-space RMS of each incremental image residual
      ``t_k - t_{k-1}``, equal analytically to ``sqrt(sum(λ[w_{k-1}:w_k]) / N)``

    ``rung_widths`` are cumulative PCA ranks ending at ``N`` (e.g. ``(148, 296, 584, 1024)``).
    ``residuals_and_targets`` emits signal-space residuals ``(t_0, (t_1 - t_0)/σ_1, ..., (x - t_{R-2})/σ_{R-1})``
    and raw targets ``(t_0, ..., t_{R-2}, x)``, all of shape ``(B, N)``.
    """

    mean: torch.Tensor
    components: torch.Tensor
    eigenvalues: torch.Tensor
    delta_rms: torch.Tensor

    def __init__(
        self,
        mean: Float[torch.Tensor, " n"],
        components: Float[torch.Tensor, "n n"],
        eigenvalues: Float[torch.Tensor, " n"],
        rung_widths: tuple[int, ...],
        delta_rms: Float[torch.Tensor, " d"] | None = None,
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
        self.rung_count = len(self.rung_widths)

        if delta_rms is None:
            if self.rung_count == 1:
                delta_rms = torch.empty(0, dtype=torch.float32, device=eigenvalues.device)
            else:
                rms_vals = [
                    (eigenvalues[start:end].float().sum() / value_count).clamp_min(RMS_EPS).sqrt()
                    for start, end in zip(self.rung_widths[:-1], self.rung_widths[1:], strict=True)
                ]
                delta_rms = torch.stack(rms_vals)
        elif delta_rms.shape != (self.rung_count - 1,):
            raise ValueError(f"expected delta_rms shape {(self.rung_count - 1,)}, got {tuple(delta_rms.shape)}")

        self.register_buffer("mean", mean.float())
        self.register_buffer("components", components.float())
        self.register_buffer("eigenvalues", eigenvalues.float())
        self.register_buffer("delta_rms", delta_rms.float())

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
    def residuals_and_targets(
        self, signal: Float[torch.Tensor, "batch n"]
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Return signal-space image residuals ``(r_0, ..., r_{R-1})`` and targets ``(t_0, ..., t_{R-2}, x)``."""
        x = signal.float()
        if self.rung_count == 1:
            return (x,), (x,)

        z = self.project(x)
        w0 = self.rung_widths[0]
        t0 = self.mean + z[:, :w0] @ self.components[:, :w0].T
        targets: list[torch.Tensor] = [t0]
        residuals: list[torch.Tensor] = [t0]

        prev_w = w0
        for idx, width in enumerate(self.rung_widths[1:-1]):
            delta = z[:, prev_w:width] @ self.components[:, prev_w:width].T
            targets.append(targets[-1] + delta)
            residuals.append(delta / self.delta_rms[idx].clamp_min(RMS_EPS))
            prev_w = width

        final_delta = x - targets[-1]
        targets.append(x)
        residuals.append(final_delta / self.delta_rms[-1].clamp_min(RMS_EPS))
        return tuple(residuals), tuple(targets)

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": "pca",
            "mean": self.mean.cpu(),
            "components": self.components.cpu(),
            "eigenvalues": self.eigenvalues.cpu(),
            "delta_rms": self.delta_rms.cpu(),
            "rung_widths": self.rung_widths,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: torch.device | str = "cpu") -> PCATeacher:
        return cls(
            mean=payload["mean"],
            components=payload["components"],
            eigenvalues=payload["eigenvalues"],
            rung_widths=tuple(payload["rung_widths"]),
            delta_rms=payload.get("delta_rms"),
        ).to(device)
