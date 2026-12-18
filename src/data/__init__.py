"""Stage 1 synchronized panel data loading, causal walk-forward splits, and text-bag providers."""

from src.data.embedding_providers import (
    FinBERTEmbeddingProvider,
    HFTransformerEmbeddingProvider,
    PrecomputedEmbeddingProvider,
    article_cache_key,
    build_embedding_cache_metadata,
    encoder_slug,
    resolve_article_text,
)
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.news_binding import (
    bind_news_to_sessions,
    bind_news_to_sessions_with_timing,
    deduplicate_session_texts,
    fold_text_cache_path,
    is_valid_english_financial_text,
    pack_daily_news_bags,
)
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.paths import local_news_path, local_prices_dir, resolve_data_root
from src.data.selective_norm import (
    FrozenGJRAnchorPanel,
    GJRParams,
    RobustExoScaler,
    precompute_frozen_gjr_anchor_panel,
    selective_revin_stage1,
)
from src.data.stage1_cache import (
    build_stage1_panel_cache,
    build_stage1_text_bag_cache,
    load_clean_universe_manifest,
    load_news_for_ticker,
    load_stage1_panel_cache,
    load_stage1_text_bag_cache,
    precache_news_for_tickers,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    FourStageFoldWindows,
    WalkForwardFold,
    purge_bars,
    stage1_walk_forward_splits,
    walk_forward_splits,
)

__all__ = [
    "DEFAULT_FOLDS", "EMBARGO_BARS", "FinBERTEmbeddingProvider", "FourStageFoldWindows",
    "FrozenGJRAnchorPanel", "GJRParams", "HFTransformerEmbeddingProvider", "IndexedTextBagStore",
    "PrecomputedEmbeddingProvider", "RobustExoScaler", "SynchronizedPanelDataset", "WalkForwardFold",
    "article_cache_key", "bind_news_to_sessions", "bind_news_to_sessions_with_timing",
    "build_embedding_cache_metadata", "build_stage1_panel_cache", "build_stage1_text_bag_cache",
    "deduplicate_session_texts", "encoder_slug", "fold_text_cache_path", "is_valid_english_financial_text",
    "load_clean_universe_manifest", "load_news_for_ticker", "load_stage1_panel_cache",
    "load_stage1_text_bag_cache", "local_news_path", "local_prices_dir", "pack_daily_news_bags",
    "precache_news_for_tickers", "precompute_frozen_gjr_anchor_panel", "purge_bars",
    "resolve_article_text", "resolve_data_root", "selective_revin_stage1",
    "stage1_panel_cache_path", "stage1_text_bag_cache_path", "stage1_walk_forward_splits", "walk_forward_splits",
]
