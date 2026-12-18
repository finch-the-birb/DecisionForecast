"""Flat dict registries for Stage 1 plug-in backbones, embeddings, aggregators, fusions, and heads."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T", bound=type[Any])

_BACKBONE_REGISTRY: dict[str, type[Any]] = {}
_EMBEDDING_PROVIDER_REGISTRY: dict[str, type[Any]] = {}
_TEXT_AGGREGATOR_REGISTRY: dict[str, type[Any]] = {}
_FUSION_REGISTRY: dict[str, type[Any]] = {}
_HEAD_REGISTRY: dict[str, type[Any]] = {}
_SCALE_HEAD_REGISTRY: dict[str, type[Any]] = {}


def _register_into(registry: dict[str, type[Any]], kind: str, name: str) -> Callable[[T], T]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} registry key must be a non-empty string, got {name!r}.")
    key = name.strip()

    def _decorator(cls: T) -> T:
        existing = registry.get(key)
        if existing is not None:
            if existing is cls:
                return cls
            raise ValueError(
                f"Duplicate {kind} registration for key {key!r}: already mapped to "
                f"{existing.__module__}.{existing.__qualname__}, cannot register {cls.__module__}.{cls.__qualname__}."
            )
        registry[key] = cls
        return cls

    return _decorator


def _lookup_from(registry: dict[str, type[Any]], kind: str, name: str) -> type[Any]:
    cls = registry.get(name.strip() if isinstance(name, str) else "")
    if cls is None:
        available = ", ".join(sorted(registry.keys())) or "<none>"
        raise ValueError(f"Unknown {kind} {name!r}. Registered {kind}s: [{available}].")
    return cls


def register_backbone(name: str) -> Callable[[T], T]:
    return _register_into(_BACKBONE_REGISTRY, "backbone", name)


def get_backbone_cls(name: str) -> type[Any]:
    return _lookup_from(_BACKBONE_REGISTRY, "backbone", name)


def list_backbones() -> list[str]:
    return sorted(_BACKBONE_REGISTRY.keys())


def register_embedding_provider(name: str) -> Callable[[T], T]:
    return _register_into(_EMBEDDING_PROVIDER_REGISTRY, "embedding_provider", name)


def get_embedding_provider_cls(name: str) -> type[Any]:
    return _lookup_from(_EMBEDDING_PROVIDER_REGISTRY, "embedding_provider", name)


def list_embedding_providers() -> list[str]:
    return sorted(_EMBEDDING_PROVIDER_REGISTRY.keys())


def register_text_aggregator(name: str) -> Callable[[T], T]:
    return _register_into(_TEXT_AGGREGATOR_REGISTRY, "text_aggregator", name)


def get_text_aggregator_cls(name: str) -> type[Any]:
    return _lookup_from(_TEXT_AGGREGATOR_REGISTRY, "text_aggregator", name)


def list_text_aggregators() -> list[str]:
    return sorted(_TEXT_AGGREGATOR_REGISTRY.keys())


def register_fusion(name: str) -> Callable[[T], T]:
    return _register_into(_FUSION_REGISTRY, "fusion", name)


def get_fusion_cls(name: str) -> type[Any]:
    return _lookup_from(_FUSION_REGISTRY, "fusion", name)


def list_fusions() -> list[str]:
    return sorted(_FUSION_REGISTRY.keys())


def register_head(name: str) -> Callable[[T], T]:
    return _register_into(_HEAD_REGISTRY, "head", name)


def get_head_cls(name: str) -> type[Any]:
    return _lookup_from(_HEAD_REGISTRY, "head", name)


def list_heads() -> list[str]:
    return sorted(_HEAD_REGISTRY.keys())


def register_scale_head(name: str) -> Callable[[T], T]:
    return _register_into(_SCALE_HEAD_REGISTRY, "scale_head", name)


def get_scale_head_cls(name: str) -> type[Any]:
    return _lookup_from(_SCALE_HEAD_REGISTRY, "scale_head", name)


def list_scale_heads() -> list[str]:
    return sorted(_SCALE_HEAD_REGISTRY.keys())
