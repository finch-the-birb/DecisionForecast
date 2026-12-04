"""FNSPID data loading, splits, and PyTorch datasets."""

from src.data.collate import forecast_collate, make_forecast_loader
from src.data.dataset import (
    FNSPIDForecastDataset,
    TickerDataStore,
    WindowIndex,
    build_datasets,
    log_text_coverage,
    precache_news_for_tickers,
    split_text_coverage,
)
from src.data.embeddings import TextEmbeddingCache
from src.data.news_binding import (
    bind_news_to_sessions,
    fold_text_cache_path,
    pack_daily_news_bags,
)
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.paths import resolve_data_root
from src.data.selective_norm import RobustExoScaler, selective_revin_stage1
from src.data.text_compact import (
    CompactTextState,
    build_compact_daily_series,
    fit_compact_state,
)
from src.data.text_series import build_daily_series, pool_window
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    FourStageFoldWindows,
    stage1_walk_forward_splits,
    walk_forward_splits,
)

__all__ = [
    "DEFAULT_FOLDS",
    "EMBARGO_BARS",
    "CompactTextState",
    "FNSPIDForecastDataset",
    "FourStageFoldWindows",
    "RobustExoScaler",
    "SynchronizedPanelDataset",
    "TextEmbeddingCache",
    "TickerDataStore",
    "WindowIndex",
    "bind_news_to_sessions",
    "build_compact_daily_series",
    "build_daily_series",
    "build_datasets",
    "fit_compact_state",
    "fold_text_cache_path",
    "forecast_collate",
    "log_text_coverage",
    "make_forecast_loader",
    "pack_daily_news_bags",
    "pool_window",
    "precache_news_for_tickers",
    "resolve_data_root",
    "selective_revin_stage1",
    "split_text_coverage",
    "stage1_walk_forward_splits",
    "walk_forward_splits",
]
