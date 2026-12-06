"""Signals and images: flat ``(B, N)`` vectors, Hilbert ordering, archive fetch, fixed 95/5 split."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from jaxtyping import Float, Int, UInt8

IMAGES_LOCAL = "data/images_32x32_gray.pt"
SPLIT_SEED = 20261123
VALIDATION_FRACTION = 0.05


def hilbert_order(side: int) -> Int[torch.Tensor, n]:
    """``order[i]`` is the row-major pixel index of Hilbert position ``i``."""
    if side <= 0 or side & (side - 1):
        raise ValueError("side must be a positive power of two")
    order = []
    for distance in range(side * side):
        x = y = 0
        rest = distance
        scale = 1
        while scale < side:
            rx = 1 & (rest // 2)
            ry = 1 & (rest ^ rx)
            if ry == 0:
                if rx == 1:
                    x, y = scale - 1 - x, scale - 1 - y
                x, y = y, x
            x += scale * rx
            y += scale * ry
            rest //= 4
            scale *= 2
        order.append(y * side + x)
    return torch.tensor(order, dtype=torch.long)


def hilbert_flatten(images: Float[torch.Tensor, "batch 1 side side"]) -> Float[torch.Tensor, "batch n"]:
    side = images.shape[-1]
    return images.flatten(1)[..., hilbert_order(side).to(images.device)]


def hilbert_unflatten(signal: Float[torch.Tensor, "batch n"]) -> Float[torch.Tensor, "batch side side"]:
    side = int(round(signal.shape[-1] ** 0.5))
    order = hilbert_order(side).to(signal.device)
    out = torch.empty_like(signal)
    out[..., order] = signal
    return out.reshape(signal.shape[0], side, side)


def ensure_images(root: str | Path, *, bucket: str, remote: str) -> Path:
    """Return the local image archive, downloading and decompressing if missing."""
    root = Path(root)
    pt_path = root / IMAGES_LOCAL
    if pt_path.is_file():
        return pt_path
    import zstandard
    from huggingface_hub import HfFileSystem

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    zst_path = pt_path.with_suffix(".pt.zst")
    if not zst_path.is_file():
        partial = zst_path.with_suffix(".partial")
        HfFileSystem(token=False).get(f"hf://buckets/{bucket}/{remote}", str(partial))
        partial.replace(zst_path)
    tmp = pt_path.with_suffix(".tmp")
    with zst_path.open("rb") as source, tmp.open("wb") as target:
        zstandard.ZstdDecompressor().copy_stream(source, target)
    tmp.replace(pt_path)
    zst_path.unlink()
    return pt_path


def load_images(path: str | Path) -> UInt8[torch.Tensor, "count 1 side side"]:
    images = torch.load(Path(path), map_location="cpu", mmap=True, weights_only=True)["images"]
    if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("expected uint8 images of shape (count, 1, side, side)")
    return images


def split_indices(count: int) -> tuple[Int[torch.Tensor, train], Int[torch.Tensor, validation]]:
    """Fixed 95/5 split, a pure function of ``count`` (matches lpap_v2 valA identically)."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(SPLIT_SEED))
    validation_count = max(1, round(count * VALIDATION_FRACTION))
    return order[validation_count:].sort().values, order[:validation_count].sort().values


def to_signal(
    images: UInt8[torch.Tensor, "batch 1 side side"], *, mean: float = 0.0, std: float = 1.0
) -> Float[torch.Tensor, "batch n"]:
    """``(images / 255 - mean) / std`` flattened into ``(B, N)`` Hilbert order."""
    values = images.to(torch.float32) / 255.0
    if mean != 0.0 or std != 1.0:
        values = (values - mean) / std
    return hilbert_flatten(values)


class ImageSet:
    """All images resident on ``device`` as uint8, yielding flat ``(B, N)`` signals."""

    def __init__(
        self,
        images: UInt8[torch.Tensor, "count 1 side side"],
        device: torch.device | str,
        *,
        normalize: bool = False,
    ) -> None:
        self.images = images.to(device)
        self.device = self.images.device
        train, validation = split_indices(images.shape[0])
        self.train = train.to(self.device)
        self.validation = validation.to(self.device)
        self._train_stats: tuple[float, float] | None = None
        self.normalize = normalize
        self.mean, self.std = self.train_stats() if normalize else (0.0, 1.0)

    def train_stats(self, chunk_size: int = 16384) -> tuple[float, float]:
        """Exact ``(mean, std)`` of ``images / 255`` over the training split (cached, float64)."""
        if self._train_stats is None:
            total = 0
            sum_x = 0.0
            sum_x2 = 0.0
            for start in range(0, self.train.numel(), chunk_size):
                idx = self.train[start : start + chunk_size]
                chunk = self.images[idx].to(torch.float32) / 255.0
                total += chunk.numel()
                sum_x += float(chunk.sum(dtype=torch.float64))
                sum_x2 += float(chunk.square().sum(dtype=torch.float64))
            mean = sum_x / total
            std = math.sqrt(max(sum_x2 / total - mean * mean, 0.0))
            if std == 0.0:
                raise ValueError("training split has zero variance; cannot normalize")
            self._train_stats = (mean, std)
        return self._train_stats

    def batch(self, indices: Int[torch.Tensor, batch]) -> Float[torch.Tensor, "batch n"]:
        return to_signal(self.images[indices.to(self.device)], mean=self.mean, std=self.std)

    def iter_train(self, chunk_size: int = 8192):
        """Yields every training signal once in fixed order (used to fit exact PCA)."""
        for start in range(0, self.train.numel(), chunk_size):
            yield self.batch(self.train[start : start + chunk_size])

    def iter_validation(self, chunk_size: int = 8192):
        """Yields every validation signal once in fixed order."""
        for start in range(0, self.validation.numel(), chunk_size):
            yield self.batch(self.validation[start : start + chunk_size])

    def sample_train(self, batch_size: int, generator: torch.Generator) -> Float[torch.Tensor, "batch n"]:
        """``generator`` lives on CPU so its state is device independent."""
        picks = torch.randint(0, self.train.numel(), (batch_size,), generator=generator)
        return self.batch(self.train[picks.to(self.device)])

    def validation_batches(self, batch_size: int, batch_count: int) -> list[Float[torch.Tensor, "batch n"]]:
        """The first ``batch_size · batch_count`` validation signals, always the same."""
        head = self.validation[: batch_size * batch_count]
        return [self.batch(chunk) for chunk in head.split(batch_size)]
