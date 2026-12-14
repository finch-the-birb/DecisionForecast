"""Stage 1 plug-in framework protocols, Selective-RevIN scope validation, and state/output contracts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch

Stage1NormScope = Literal["none", "target_only"]
VALID_STAGE1_NORM_SCOPES: tuple[str, ...] = ("none", "target_only")


def validate_stage1_norm_scope(norm_scope: str) -> Stage1NormScope:
    """Enforce Selective-RevIN invariant: never instance-normalize exogenous vol/macro channels."""
    if norm_scope == "none":
        return "none"
    if norm_scope == "target_only":
        return "target_only"
    raise ValueError(
        f"Invalid Stage 1 norm_scope={norm_scope!r}; expected one of "
        f"{VALID_STAGE1_NORM_SCOPES}. Selective-RevIN forbids instance-normalizing "
        "x_exo volatility/macro channels (e.g. 'all' or 'non_target_only')."
    )


@dataclass(frozen=True)
class FusionState:
    """Immutable multimodal fusion output carrying pooled representation and auxiliary diagnostics.

    Shapes:
        h_repr: ``[B, d_repr]`` float32 pooled representation for quantile/scale heads.
        news_scale_feats: ``[B, 4]`` float32 causal news-volume summary or ``None``.
    """

    h_repr: torch.Tensor
    branch_aux: dict[str, Any] | None = None
    news_scale_feats: torch.Tensor | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass
class Stage1Output:
    """Unified Stage 1 probabilistic forecast output consumed by evaluation and Stage 2 SOCP.

    Shapes:
        q_hat: ``[..., H, Q]`` denormalized cumulative log-return quantiles.
        sigma_h: ``[..., H]`` strictly positive horizon scale estimates.
        valid_mask: ``[...]`` boolean mask of valid samples/assets or ``None``.
    """

    q_hat: torch.Tensor
    sigma_h: torch.Tensor
    valid_mask: torch.Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TSBackboneProtocol(Protocol):
    """Pure numerical time-series backbone encoding lookback windows into tokens and pooled repr."""

    d_token: int
    d_repr: int

    def encode_tokens(
        self,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``x_endo [B, L, d_endo]`` and ``x_exo [B, L, d_exo]`` into ``[B, T_tok, d_token]``."""
        ...

    def pool_tokens_to_repr(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool token sequence ``[B, T_tok, d_token]`` into ``[B, d_repr]``."""
        ...


@runtime_checkable
class EmbeddingProviderProtocol(Protocol):
    """Plug-in frozen text embedding provider mapping raw strings to dense vectors."""

    provider_name: str
    raw_dim: int

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode ``M`` strings into ``[M, raw_dim]`` ``float16`` or ``float32`` array."""
        ...


@runtime_checkable
class TextBagAggregatorProtocol(Protocol):
    """Daily news-bag aggregator mapping ``[K, M, raw_dim]`` bags to ``[K, out_dim]`` representations."""

    raw_dim: int
    out_dim: int

    def forward(
        self,
        bag_embs: torch.Tensor,
        bag_mask: torch.Tensor,
        bag_ages: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate ``bag_embs [K, M, raw_dim]`` under ``bag_mask [K, M]`` into ``[K, out_dim]``."""
        ...


@runtime_checkable
class FusionProtocol(Protocol):
    """Multimodal token/representation fusion block returning an immutable :class:`FusionState`."""

    def forward(
        self,
        tokens: torch.Tensor,
        pool_fn: Callable[[torch.Tensor], torch.Tensor],
        x_text: torch.Tensor | None = None,
    ) -> FusionState:
        """Fuse numerical ``tokens [B, T_tok, d_token]`` with optional ``x_text [B, L, d_text]``."""
        ...


@runtime_checkable
class QuantileHeadProtocol(Protocol):
    """Normalized quantile shape head mapping ``h_repr [B, d_repr]`` to ``q_tilde [B, H, Q]``."""

    horizon: int
    n_quantiles: int

    def forward(
        self,
        h_repr: torch.Tensor,
        *,
        regime_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project ``h_repr [B, d_repr]`` into normalized quantiles ``[B, H, Q]``."""
        ...


@runtime_checkable
class ScaleHeadProtocol(Protocol):
    """Causal horizon volatility scale head producing strictly positive ``sigma_h [B, H]``."""

    horizon: int

    def forward(
        self,
        *,
        x_endo: torch.Tensor,
        x_exo: torch.Tensor | None = None,
        revin_sigma: torch.Tensor,
        gjr_cum_sigma: torch.Tensor | None = None,
        regime_stats: torch.Tensor | None = None,
        h_enc: torch.Tensor | None = None,
        news_scale_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Estimate strictly positive horizon scale ``sigma_h [B, H]``."""
        ...
