"""CLI to build Stage 1 synchronized panel and fold-isolated FinBERT text-bag caches."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import _load_news_for_ticker, precache_news_for_tickers
from src.data.paths import local_news_path, local_prices_dir, resolve_data_root
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    extract_finbert_hidden_states,
    load_stage1_panel_cache,
    load_ticker_ohlcv,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits

log = logging.getLogger(__name__)


def _resolve_macro_csv(
    explicit: Path | None,
    candidates: Sequence[Path],
    label: str,
) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"{label} CSV not found at {explicit}")
        return explicit
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate {label} CSV; searched: {searched}")


def _load_macro_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_map = {str(c).strip().lower(): str(c) for c in df.columns}
    if "date" not in col_map:
        raise KeyError(f"{path} missing 'Date' column; columns={list(df.columns)}")
    date_col = col_map["date"]
    parsed = pd.to_datetime(df[date_col], utc=True, errors="coerce")
    df = df.loc[~parsed.isna()].copy()
    df[date_col] = pd.DatetimeIndex(parsed[~parsed.isna()]).tz_convert(None).normalize()
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col], keep="last")
    return df.set_index(date_col)


def _parse_close_time(close_time: str) -> tuple[int, int]:
    parts = str(close_time).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"close_time must be HH:MM, got {close_time!r}")
    return int(parts[0]), int(parts[1])


def diagnose_panel_tradable_coverage(
    panel: Mapping[str, Any],
    *,
    folds: Sequence[int] = (1, 2, 3),
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
) -> dict[str, Any]:
    """Report per-fold active-ticker count (>=2 valid Test bars) and inactive tickers."""
    calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
    tickers = [str(t) for t in np.asarray(panel["tickers"]).tolist()]
    is_tradable = np.asarray(panel["is_tradable_panel"], dtype=bool)
    n_tickers = len(tickers)
    if is_tradable.shape != (len(calendar), n_tickers):
        raise ValueError(
            f"is_tradable_panel shape {is_tradable.shape} does not match ({len(calendar)}, {n_tickers})"
        )

    fold_reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        if fid < 1 or fid > len(DEFAULT_FOLDS):
            raise ValueError(f"Unsupported fold_id {fid}; expected 1..{len(DEFAULT_FOLDS)}")
        fw = stage1_walk_forward_splits(
            calendar,
            horizon=int(horizon),
            embargo=int(embargo_bars),
            lookback=int(lookback),
            folds=(DEFAULT_FOLDS[fid - 1],),
        )[0]
        val2_origins = fw.val2_end_idx - 1
        test_origins = fw.test_end_idx - 1
        val2_counts = np.sum(is_tradable[val2_origins], axis=0)
        test_counts = np.sum(is_tradable[test_origins], axis=0)

        n_active_tickers = int(np.sum(test_counts >= 2))
        inactive_tickers = [
            tickers[k]
            for k in range(n_tickers)
            if int(val2_counts[k]) == 0 or int(test_counts[k]) == 0
        ]
        fold_reports[fid] = {
            "n_tickers": n_tickers,
            "n_active_tickers": n_active_tickers,
            "inactive_tickers": inactive_tickers,
            "val2_bars": int(val2_origins.size),
            "test_bars": int(test_origins.size),
        }

    return {
        "n_tickers": n_tickers,
        "folds": fold_reports,
    }


def _log_panel_coverage_report(report: Mapping[str, Any], *, context: str) -> None:
    folds_map = report.get("folds", {})
    for fid, info in sorted(folds_map.items()):
        log.info(
            "%s fold=%d: n_active_tickers=%d/%d (val2_bars=%d, test_bars=%d)",
            context,
            int(fid),
            int(info["n_active_tickers"]),
            int(info["n_tickers"]),
            int(info["val2_bars"]),
            int(info["test_bars"]),
        )
        inactive = info.get("inactive_tickers") or []
        if inactive:
            log.warning(
                "%s fold=%d inactive_tickers (zero is_tradable on Val-2 or Test): %s",
                context,
                int(fid),
                ", ".join(str(t) for t in inactive),
            )


def diagnose_existing_panel_caches(
    *,
    root: Path,
    ticker_set: str,
    folds: Sequence[int],
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
) -> tuple[list[Path], dict[int, dict[str, Any]]]:
    """Load existing Stage 1 panel caches and log per-fold tradable ticker diagnostics."""
    checked_paths: list[Path] = []
    reports: dict[int, dict[str, Any]] = {}
    for raw_fid in folds:
        fid = int(raw_fid)
        cache_path = stage1_panel_cache_path(root, ticker_set, fid)
        if not cache_path.is_file():
            raise FileNotFoundError(f"Stage 1 panel cache not found at {cache_path}")
        panel = load_stage1_panel_cache(cache_path)
        diag = diagnose_panel_tradable_coverage(
            panel,
            folds=(fid,),
            horizon=horizon,
            embargo_bars=embargo_bars,
            lookback=lookback,
        )
        _log_panel_coverage_report(diag, context=f"cache[{cache_path.name}]")
        reports[fid] = diag["folds"][fid]
        checked_paths.append(cache_path)
    return checked_paths, reports


def prepare_stage1_caches(
    *,
    root: Path,
    tickers: Sequence[str],
    ticker_set: str,
    folds: Sequence[int],
    spy_path: Path | None = None,
    vix_path: Path | None = None,
    start_date: str | None = "2015-01-01",
    end_date: str | None = "2023-12-31",
    build_panel: bool = True,
    build_text: bool = True,
    news_source: str = "nasdaq_exteral_data",
    model_name: str = "ProsusAI/finbert",
    layer_mode: Literal["layer11", "scalar_mix"] = "layer11",
    max_articles_per_day: int = 8,
    article_field: str = "Lsa_summary",
    article_fallback: str = "title",
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
    batch_size: int = 32,
    max_length: int = 256,
    device: str | None = None,
    overwrite: bool = False,
    encoder_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    horizon: int = 10,
    embargo_bars: int = 14,
    lookback: int = 96,
) -> list[Path]:
    """Build fold-isolated Stage 1 panel and/or FinBERT text-bag caches."""
    prices_dir = local_prices_dir(root)
    spy_csv = _resolve_macro_csv(
        spy_path,
        (
            prices_dir / "SPY.csv",
            prices_dir / "spy.csv",
            root / "SPY.csv",
            root / "macro" / "SPY.csv",
            root / "Stock_price" / "SPY.csv",
        ),
        "SPY",
    )
    vix_csv = _resolve_macro_csv(
        vix_path,
        (
            prices_dir / "VIX.csv",
            prices_dir / "^VIX.csv",
            prices_dir / "vix.csv",
            root / "VIX.csv",
            root / "macro" / "VIX.csv",
            root / "Stock_price" / "VIX.csv",
        ),
        "VIX",
    )
    spy_df = _load_macro_df(spy_csv)
    vix_df = _load_macro_df(vix_csv)

    ticker_list = [str(t) for t in tickers]
    written_paths: list[Path] = []
    panel: dict[str, Any] | None = None
    calendar: pd.DatetimeIndex | None = None

    if build_panel:
        ticker_frames = {t: load_ticker_ohlcv(prices_dir, t) for t in ticker_list}
        panel = build_stage1_panel_arrays(
            ticker_frames,
            spy_df,
            vix_df,
            ticker_list,
            start_date=start_date,
            end_date=end_date,
        )
        try:
            diag = diagnose_panel_tradable_coverage(
                panel,
                folds=folds,
                horizon=horizon,
                embargo_bars=embargo_bars,
                lookback=lookback,
            )
            _log_panel_coverage_report(diag, context=f"panel[{ticker_set}]")
        except ValueError as exc:
            log.info("Skipping panel tradable coverage diagnostics: %s", exc)
        calendar = pd.DatetimeIndex(pd.to_datetime(panel["calendar"])).normalize()
        for fold_id in folds:
            out_path = stage1_panel_cache_path(root, ticker_set, int(fold_id))
            if out_path.is_file() and not overwrite:
                log.info("Panel cache exists, skipping: %s", out_path)
            else:
                save_stage1_panel_cache(out_path, panel)
                log.info("Saved Stage 1 panel cache: %s", out_path)
            written_paths.append(out_path)
    elif build_text:
        cal_idx = pd.DatetimeIndex(spy_df.index).normalize()
        if start_date is not None:
            cal_idx = cal_idx[cal_idx >= pd.Timestamp(start_date).normalize()]
        if end_date is not None:
            cal_idx = cal_idx[cal_idx <= pd.Timestamp(end_date).normalize()]
        calendar = cal_idx

    if build_text:
        assert calendar is not None
        if local_news_path(root, news_source).is_file():
            precache_news_for_tickers(root, news_source, ticker_list)
        news_by_ticker = {t: _load_news_for_ticker(root, t, news_source) for t in ticker_list}
        resolved_encoder: Callable[[Sequence[str]], np.ndarray]
        if encoder_fn is not None:
            resolved_encoder = encoder_fn
        else:
            def _finbert_encode(texts: Sequence[str]) -> np.ndarray:
                return extract_finbert_hidden_states(
                    texts,
                    model_name=model_name,
                    layer_mode=layer_mode,
                    batch_size=batch_size,
                    max_length=max_length,
                    device=device,
                )

            resolved_encoder = _finbert_encode

        for fold_id in folds:
            out_path = stage1_text_bag_cache_path(
                root, ticker_set, int(fold_id), layer_mode=layer_mode
            )
            if out_path.is_file() and not overwrite:
                log.info("Text-bag cache exists, skipping: %s", out_path)
            else:
                text_cache = build_fold_text_bag_cache(
                    news_by_ticker,
                    calendar,
                    ticker_list,
                    int(fold_id),
                    encoder_fn=resolved_encoder,
                    max_articles_per_day=max_articles_per_day,
                    article_field=article_field,
                    article_fallback=article_fallback,
                    market_tz=market_tz,
                    close_hour=close_hour,
                    close_minute=close_minute,
                )
                save_stage1_text_bag_cache(out_path, text_cache)
                log.info("Saved Stage 1 text-bag cache: %s", out_path)
            written_paths.append(out_path)

    return written_paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Stage 1 synchronized panel and fold-isolated FinBERT text-bag caches."
    )
    parser.add_argument("--config", default="configs/data/fnspid_stage1.yaml")
    parser.add_argument("--root", default=None, help="Override FNSPID data root directory.")
    parser.add_argument("--ticker-set", default="paper", choices=["dev", "paper"])
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--spy-path", type=Path, default=None)
    parser.add_argument("--vix-path", type=Path, default=None)
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--skip-panel", action="store_true")
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument(
        "--layer-mode",
        default=None,
        choices=["layer11", "scalar_mix"],
    )
    parser.add_argument("--max-articles-per-day", type=int, default=8)
    parser.add_argument("--article-field", default="Lsa_summary")
    parser.add_argument("--article-fallback", default="title")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--diagnose-only",
        action="store_true",
        help="Inspect existing panel caches and report per-fold active/inactive tickers without rebuilding.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg = OmegaConf.load(args.config)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected DictConfig from {args.config}, got {type(cfg)!r}")

    root = Path(args.root).resolve() if args.root else resolve_data_root(str(cfg.root))
    tickers = [str(t) for t in cfg.tickers[args.ticker_set]]
    folds = [int(f) for f in (args.folds if args.folds is not None else cfg.folds)]
    horizon = int(cfg.get("horizon", 10))
    embargo_bars = int(cfg.get("embargo_bars", 14))
    lookback = int(cfg.get("lookback_T", 96))

    if args.diagnose_only:
        checked_paths, _ = diagnose_existing_panel_caches(
            root=root,
            ticker_set=args.ticker_set,
            folds=folds,
            horizon=horizon,
            embargo_bars=embargo_bars,
            lookback=lookback,
        )
        return checked_paths

    text_cfg = cfg.get("text", {})
    text_enabled = bool(text_cfg.get("enabled", True))
    layer_mode: Literal["layer11", "scalar_mix"] = str(
        args.layer_mode or text_cfg.get("layer_mode", "layer11")
    )  # type: ignore[assignment]
    model_name = str(args.model_name or text_cfg.get("encoder", "ProsusAI/finbert"))
    market_tz = str(text_cfg.get("market_tz", "America/New_York"))
    close_hour, close_minute = _parse_close_time(str(text_cfg.get("close_time", "16:00")))
    news_source = str(cfg.get("news_source", "nasdaq_exteral_data"))

    return prepare_stage1_caches(
        root=root,
        tickers=tickers,
        ticker_set=args.ticker_set,
        folds=folds,
        spy_path=args.spy_path,
        vix_path=args.vix_path,
        start_date=args.start_date,
        end_date=args.end_date,
        build_panel=not args.skip_panel,
        build_text=(not args.skip_text) and text_enabled,
        news_source=news_source,
        model_name=model_name,
        layer_mode=layer_mode,
        max_articles_per_day=args.max_articles_per_day,
        article_field=args.article_field,
        article_fallback=args.article_fallback,
        market_tz=market_tz,
        close_hour=close_hour,
        close_minute=close_minute,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        overwrite=args.overwrite,
        horizon=horizon,
        embargo_bars=embargo_bars,
        lookback=lookback,
    )


if __name__ == "__main__":
    main()
