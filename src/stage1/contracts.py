"""Stage 1 plug-in framework protocols, Selective-RevIN scope validation, and state/output contracts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, runtime_checkable

import numpy as np
import torch

NormScope = Literal["none", "target_only", "all"]
Stage1NormScope = NormScope
ALLOWED_STAGE1_NORM_SCOPES: Final[tuple[NormScope, ...]] = ("none", "target_only")
VALID_STAGE1_NORM_SCOPES: tuple[str, ...] = ALLOWED_STAGE1_NORM_SCOPES


def validate_stage1_norm_scope(norm_scope: str, *, allow_unsafe_norm_scope: bool = False) -> NormScope:
    """Enforce Selective-RevIN invariant unless unsafe ablation ``norm_scope='all'`` is explicitly enabled."""
    if norm_scope == "none":
        return "none"
    if norm_scope == "target_only":
        return "target_only"
    if allow_unsafe_norm_scope and norm_scope == "all":
        return "all"
    expected = (*ALLOWED_STAGE1_NORM_SCOPES, "all") if allow_unsafe_norm_scope else ALLOWED_STAGE1_NORM_SCOPES
    raise ValueError(
        f"Invalid Stage 1 norm_scope={norm_scope!r}; expected one of {expected}. "
        "Selective-RevIN forbids instance-normalizing x_exo volatility/macro channels."
    )


@dataclass(frozen=True)
class FusionState:
    """Immutable multimodal fusion output carrying pooled representation ``[B, d_repr]`` and diagnostics."""

    h_repr: torch.Tensor
    branch_aux: dict[str, Any] | None = None
    news_scale_feats: torch.Tensor | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass
class Stage1Output:
    """Unified Stage 1 forecast output ``(q_hat [..., H, Q], sigma_h [..., H], valid_mask)``."""

    q_hat: torch.Tensor
    sigma_h: torch.Tensor
    valid_mask: torch.Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TSBackboneProtocol(Protocol):
    d_token: int
    d_repr: int

    def encode_tokens(self, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None) -> torch.Tensor: ...
    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class EmbeddingProviderProtocol(Protocol):
    provider_name: str
    raw_dim: int

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class TextBagAggregatorProtocol(Protocol):
    raw_dim: int
    out_dim: int

    def forward(self, bag_embs: torch.Tensor, bag_mask: torch.Tensor, bag_ages: torch.Tensor | None = None) -> torch.Tensor: ...


@runtime_checkable
class FusionProtocol(Protocol):
    def forward(
        self, tokens: torch.Tensor, pool_fn: Callable[[torch.Tensor], torch.Tensor], x_text: torch.Tensor | None = None
    ) -> FusionState: ...


@runtime_checkable
class QuantileHeadProtocol(Protocol):
    horizon: int
    n_quantiles: int

    def forward(self, h_repr: torch.Tensor, *, regime_stats: torch.Tensor | None = None) -> torch.Tensor: ...


@runtime_checkable
class ScaleHeadProtocol(Protocol):
    horizon: int

    def forward(
        self, *, x_endo: torch.Tensor, x_exo: torch.Tensor | None = None, revin_sigma: torch.Tensor,
        gjr_cum_sigma: torch.Tensor | None = None, regime_stats: torch.Tensor | None = None,
        h_enc: torch.Tensor | None = None, news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
