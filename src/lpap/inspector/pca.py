"""Exact fp64 PCA reference basis for bit-matched rate–distortion comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lpap.data import ImageSet


@dataclass(frozen=True)
class PCAReference:
    """Exact fp64 PCA basis fitted on the training split (Hilbert-ordered signals)."""

    mean: torch.Tensor  # (N,) float32
    components: torch.Tensor  # (N, N) float32, rows sorted by descending variance
    eigenvalues: torch.Tensor  # (N,) float32

    def mse_curve(self, signals: torch.Tensor) -> np.ndarray:
        """Mean squared error for exact PCA truncation at every ``k = 1..N``."""
        centered = signals.float() - self.mean
        proj = centered @ self.components.T
        proj_sq = proj.square().mean(dim=0)  # (N,)
        total = centered.square().mean(dim=0).sum()
        # Residual MSE after keeping the first k components: (total - cumsum(proj_sq)) / N.
        cum = torch.cumsum(proj_sq, dim=0)
        mse = (total - cum).clamp_min(0.0) / signals.shape[-1]
        return mse.cpu().numpy()

    def reconstruct(self, signals: torch.Tensor, k: int) -> torch.Tensor:
        """Exact rank-``k`` PCA reconstruction in Hilbert signal space."""
        k_clamped = max(1, min(int(k), self.components.shape[0]))
        basis = self.components[:k_clamped]
        centered = signals.float() - self.mean
        return self.mean + (centered @ basis.T) @ basis


def fit_or_load_pca_ref(dataset: ImageSet, cache_path: Path | None = None) -> PCAReference:
    """Fit exact fp64 PCA on ``dataset.iter_train()``, caching to ``cache_path`` when given."""
    if cache_path is not None and cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (
            isinstance(payload, dict)
            and payload.get("n_train") == int(dataset.train.numel())
            and payload.get("dim") == int(dataset.images.shape[-1] ** 2)
        ):
            return PCAReference(
                mean=payload["mean"].float(),
                components=payload["components"].float(),
                eigenvalues=payload["eigenvalues"].float(),
            )

    dim = int(dataset.images.shape[-1] ** 2)
    sum_x = torch.zeros(dim, dtype=torch.float64)
    sum_xx = torch.zeros((dim, dim), dtype=torch.float64)
    count = 0
    for batch in dataset.iter_train(chunk_size=4096):
        x = batch.detach().cpu().to(torch.float64)
        sum_x += x.sum(dim=0)
        sum_xx += x.T @ x
        count += x.shape[0]

    mean = sum_x / count
    cov = sum_xx / count - torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    ref = PCAReference(
        mean=mean.float(),
        components=eigvecs[:, order].T.contiguous().float(),
        eigenvalues=eigvals[order].clamp_min(0.0).float(),
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        torch.save(
            {
                "n_train": count,
                "dim": dim,
                "mean": ref.mean,
                "components": ref.components,
                "eigenvalues": ref.eigenvalues,
            },
            tmp,
        )
        tmp.replace(cache_path)
    return ref
