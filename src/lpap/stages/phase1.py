"""Phase 1: fit and save the frozen exact PCA teacher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lpap.data import ImageSet
from lpap.losses import signal_l2
from lpap.pca import PCATeacher
from lpap.runtime import checkpoint
from lpap.runtime.config import to_dict
from lpap.stages._common import PCA_FILE, default_device, load_dataset, make_store, resolve_configs


@dataclass
class Phase1Result:
    run: str
    path: Path
    metrics: dict[str, float]


def fit(
    root: str | Path,
    *,
    run: str = "phase1-pca",
    batch_size: int = 2048,
    upload: bool = True,
    images_path: Path | None = None,
    model_overrides: dict[str, Any] | None = None,
    storage_overrides: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> Phase1Result:
    """Fit exact float64 PCA over the training split, validate on valA, and save ``pca.pt``."""
    root = Path(root)
    device = device or default_device()
    model, storage = resolve_configs(model_overrides, storage_overrides)
    dataset = load_dataset(root, storage, device, images_path=images_path)
    return fit_on_dataset(
        dataset, root=root, run=run, model=model, storage=storage, batch_size=batch_size, upload=upload, device=device
    )


@torch.no_grad()
def fit_on_dataset(
    dataset: ImageSet,
    *,
    root: Path,
    run: str,
    model: Any,
    storage: Any,
    batch_size: int = 2048,
    upload: bool = True,
    device: torch.device | None = None,
) -> Phase1Result:
    device = device or default_device()
    pca = PCATeacher.fit(dataset.iter_train(batch_size), model.rung_widths).to(device)

    pair_names = [spec.name for spec in model.pairs]
    totals = [0.0 for _ in pair_names]
    count = 0
    for batch in dataset.iter_validation(batch_size):
        _, targets = pca.residuals_and_targets(batch)
        bsz = batch.shape[0]
        count += bsz
        for idx, target in enumerate(targets):
            totals[idx] += float(signal_l2(target, batch).item()) * bsz

    metrics: dict[str, float] = {}
    for idx, name in enumerate(pair_names):
        metrics[f"pca_mse/{name}"] = totals[idx] / max(count, 1)
    for idx, name in enumerate(pair_names[1:]):
        metrics[f"delta_rms/{name}"] = float(pca.delta_rms[idx].item())

    store = make_store(root, storage, upload=upload)
    out_path = store.local(run, PCA_FILE)
    checkpoint.save(
        {
            "stage": "phase1",
            "model": to_dict(model),
            "pca": pca.to_payload(),
            "metrics": metrics,
        },
        out_path,
    )
    if store.remote:
        store.push(run, [PCA_FILE], f"{run}: phase 1 exact PCA teacher")
    return Phase1Result(run=run, path=out_path, metrics=metrics)
