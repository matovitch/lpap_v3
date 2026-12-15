"""Strict TOML → frozen dataclass loader.

Every field is required, except ``Optional`` fields, which default to ``None``.
Unknown keys are errors. Overrides use dotted keys, e.g. ``{"surrogate.tau": [0.05, 0.03, 0.02]}``.
"""

from __future__ import annotations

import dataclasses
import tomllib
import types
import typing
from dataclasses import dataclass
from importlib import resources
from typing import Any, TypeVar

from lpap.bottleneck import VALID_BOTTLENECKS
from lpap.geometry import PairSpec
from lpap.resolver import ResolverConfig
from lpap.surrogate import SurrogateConfig

T = TypeVar("T")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelConfig:
    value_count: int
    transform_blocks: int
    restorer_blocks: tuple[int, ...]
    resmlp_d_ff: int
    surrogate: SurrogateConfig
    resolver: ResolverConfig
    pairs: tuple[PairSpec, ...]
    bottleneck: str | None = None
    matryoshka_cutoffs: tuple[int, ...] | None = None
    topk_ks: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.bottleneck is None:
            object.__setattr__(self, "bottleneck", "lpap")
        if self.bottleneck not in VALID_BOTTLENECKS:
            raise ConfigError(f"bottleneck must be one of {VALID_BOTTLENECKS}, got {self.bottleneck!r}")
        if self.value_count <= 0 or self.value_count % 2 != 0:
            raise ConfigError(f"value_count must be a positive even integer, got {self.value_count}")
        if self.transform_blocks < 0:
            raise ConfigError(f"transform_blocks must be non-negative, got {self.transform_blocks}")
        if self.resmlp_d_ff <= 0:
            raise ConfigError(f"resmlp_d_ff must be positive, got {self.resmlp_d_ff}")
        if not self.pairs:
            raise ConfigError("pairs must not be empty")
        if self.pairs[-1].bucket_count != self.value_count or self.pairs[-1].k_max != 1:
            raise ConfigError(
                f"last pair must be lossless (bucket_count={self.value_count}, k_max=1), got {self.pairs[-1]}"
            )

        if self.bottleneck == "matryoshka":
            if self.topk_ks is not None:
                raise ConfigError("topk_ks is only valid when bottleneck='topk'")
            self._validate_cutoff_list("matryoshka_cutoffs", self.matryoshka_cutoffs)
            return

        if self.bottleneck == "topk":
            if self.matryoshka_cutoffs is not None:
                raise ConfigError("matryoshka_cutoffs is only valid when bottleneck='matryoshka'")
            self._validate_cutoff_list("topk_ks", self.topk_ks)
            return

        if self.matryoshka_cutoffs is not None:
            raise ConfigError("matryoshka_cutoffs is only valid when bottleneck='matryoshka'")
        if self.topk_ks is not None:
            raise ConfigError("topk_ks is only valid when bottleneck='topk'")
        for spec in self.pairs[:-1]:
            if spec.bucket_count >= self.value_count or self.value_count % spec.bucket_count != 0:
                raise ConfigError(
                    f"non-final pair {spec.name!r} must be lossy and divide value_count={self.value_count}"
                )
        bucket_counts = [spec.bucket_count for spec in self.pairs]
        if any(a >= b for a, b in zip(bucket_counts, bucket_counts[1:], strict=False)):
            raise ConfigError(f"pairs must have strictly increasing bucket_count, got {bucket_counts}")
        n_lossy = len(self.pairs) - 1
        if len(self.restorer_blocks) != n_lossy:
            raise ConfigError("restorer_blocks length must match number of lossy pairs")
        n_tau = len(self.surrogate.tau)
        if n_tau not in (1, n_lossy):
            raise ConfigError(f"surrogate.tau length must be 1 (broadcast) or {n_lossy} (per lossy pair), got {n_tau}")
        n_tau_min = len(self.surrogate.tau_min)
        if n_tau_min not in (1, n_lossy):
            raise ConfigError(
                f"surrogate.tau_min length must be 1 (broadcast) or {n_lossy} (per lossy pair), got {n_tau_min}"
            )
        for i in range(n_lossy):
            if self.surrogate.tau_min_for(i) > self.surrogate.tau_for(i):
                raise ConfigError(
                    f"surrogate.tau_min[{i}] ({self.surrogate.tau_min_for(i)}) exceeds "
                    f"surrogate.tau[{i}] ({self.surrogate.tau_for(i)})"
                )

    def _validate_cutoff_list(self, field_name: str, values: tuple[int, ...] | None) -> None:
        if not values:
            raise ConfigError(f"{field_name} must be a non-empty list when bottleneck={self.bottleneck!r}")
        if any(c <= 0 or c >= self.value_count for c in values):
            raise ConfigError(f"{field_name} must lie in [1, {self.value_count - 1}], got {values}")
        if any(a >= b for a, b in zip(values, values[1:], strict=False)):
            raise ConfigError(f"{field_name} must be strictly increasing, got {values}")
        if len(self.restorer_blocks) != len(values):
            raise ConfigError(
                f"restorer_blocks length ({len(self.restorer_blocks)}) must match {field_name} length ({len(values)})"
            )

    @property
    def is_matryoshka(self) -> bool:
        return self.bottleneck == "matryoshka"

    @property
    def is_topk(self) -> bool:
        return self.bottleneck == "topk"

    @property
    def matryoshka_specs(self) -> tuple[tuple[str, int], ...]:
        if not self.is_matryoshka or self.matryoshka_cutoffs is None:
            return ()
        return tuple((f"m{cutoff}", cutoff) for cutoff in self.matryoshka_cutoffs)

    @property
    def topk_specs(self) -> tuple[tuple[str, int], ...]:
        if not self.is_topk or self.topk_ks is None:
            return ()
        return tuple((f"k{k}", k) for k in self.topk_ks)

    @property
    def lossy_tier_names(self) -> tuple[str, ...]:
        if self.is_matryoshka:
            return tuple(name for name, _ in self.matryoshka_specs)
        if self.is_topk:
            return tuple(name for name, _ in self.topk_specs)
        return tuple(spec.name for spec in self.lossy_pairs)

    @property
    def lossy_pairs(self) -> tuple[PairSpec, ...]:
        return self.pairs[:-1]

    @property
    def lossless_pair(self) -> PairSpec:
        return self.pairs[-1]

    def pair(self, name: str) -> PairSpec:
        for spec in self.pairs:
            if spec.name == name:
                return spec
        raise KeyError(name)


@dataclass(frozen=True)
class StorageConfig:
    images_bucket: str
    images_remote: str
    artifacts_repo: str


def _is_optional(annotation: Any) -> bool:
    return typing.get_origin(annotation) in (typing.Union, types.UnionType) and type(None) in typing.get_args(
        annotation
    )


def _convert(annotation: Any, value: Any, path: str) -> Any:
    if _is_optional(annotation):
        if value is None:
            return None
        (inner,) = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return _convert(inner, value, path)
    if dataclasses.is_dataclass(annotation):
        return from_dict(annotation, value, path)
    origin = typing.get_origin(annotation)
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{path}: expected a list")
        (item, ellipsis) = typing.get_args(annotation)
        assert ellipsis is Ellipsis
        return tuple(_convert(item, element, f"{path}[{index}]") for index, element in enumerate(value))
    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if annotation in (int, float, str, bool):
        if type(value) is not annotation:
            raise ConfigError(f"{path}: expected {annotation.__name__}, got {type(value).__name__}")
        return value
    raise ConfigError(f"{path}: unsupported type {annotation!r}")


def from_dict(cls: type[T], data: Any, path: str = "") -> T:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or cls.__name__}: expected a table")
    hints = typing.get_type_hints(cls)
    fields = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(data) - fields)
    if unknown:
        raise ConfigError(f"{path or cls.__name__}: unknown keys {unknown}")
    values = {}
    for name in fields:
        where = f"{path}.{name}" if path else name
        if name not in data:
            if _is_optional(hints[name]):
                values[name] = None
                continue
            raise ConfigError(f"{where}: missing")
        values[name] = _convert(hints[name], data[name], where)
    return cls(**values)


def apply_overrides(data: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Set dotted keys. New leaves are allowed (optional fields absent from the TOML); ``from_dict`` rejects typos."""
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        table = data
        for key in parents:
            if not isinstance(table.get(key), dict):
                raise ConfigError(f"{dotted}: no table {key!r}")
            table = table[key]
        table[leaf] = value
    return data


def load(cls: type[T], name: str, overrides: dict[str, Any] | None = None) -> T:
    """Load ``lpap/configs/<name>.toml`` into ``cls``."""
    text = resources.files("lpap.configs").joinpath(f"{name}.toml").read_text()
    return from_dict(cls, apply_overrides(tomllib.loads(text), overrides or {}))


def load_model(overrides: dict[str, Any] | None = None) -> ModelConfig:
    return load(ModelConfig, "model", overrides)


def load_storage(overrides: dict[str, Any] | None = None) -> StorageConfig:
    return load(StorageConfig, "storage", overrides)


def to_dict(config: Any) -> dict[str, Any]:
    """Resolved config, stored in every checkpoint."""
    return dataclasses.asdict(config)
