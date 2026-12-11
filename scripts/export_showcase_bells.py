"""Export a compact (<5 MB) Fold-2 showcase .npz bundle for Fig 6 (quantile corridors & density bells)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.run_stage1_oos_eval import _load_model_folds, _resolve_panel_cache_file
from src.data.stage1_cache import load_stage1_panel_cache
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    stage1_walk_forward_splits,
)
from src.evaluation.asymmetric_cqr_aci import ScoreScaleMode, TailShiftMode
from src.evaluation.oos_pipeline import stitch_calibrated_oos_folds
from src.models.quantile_losses import STAGE1_QUANTILES


def _parse_fold2_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --fold2-spec {spec!r}; expected MODEL_NAME=FOLD2_DIR")
    name_raw, dir_raw = spec.split("=", 1)
    name = name_raw.strip()
    fold_dir = Path(dir_raw.strip())
    if not name or not str(fold_dir):
        raise ValueError(f"Invalid --fold2-spec {spec!r}; empty name or path")
    return name, fold_dir


def _resolve_text_bags_path(
    data_root: Path,
    ticker_set: str,
    fold_id: int,
    explicit_path: Path | None,
) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    candidates = [
        data_root / "cache" / f"stage1_text_bags_{ticker_set}_layer11_fold{fold_id}.npz",
        data_root / f"stage1_text_bags_{ticker_set}_layer11_fold{fold_id}.npz",
        data_root / "cache" / f"stage1_text_bags_{ticker_set}_fold{fold_id}.npz",
        data_root / f"stage1_text_bags_{ticker_set}_fold{fold_id}.npz",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _extract_test_dates_and_tickers(
    data_root: Path,
    ticker_set: str,
    fold_id: int,
    t_test: int,
    n_tickers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (dates_str[T_test], tickers_str[N], test_origins[T_test] | None)."""
    cache_path = _resolve_panel_cache_file(data_root, ticker_set, fold_id)
    if cache_path.is_file():
        cache = load_stage1_panel_cache(cache_path)
        calendar = pd.DatetimeIndex(cache["calendar"])
        tickers = np.asarray([str(t) for t in cache["tickers"]], dtype=str)
        if len(tickers) != n_tickers:
            tickers = np.asarray([f"T{i:03d}" for i in range(n_tickers)], dtype=str)
        # Try to align walk-forward test origins
        test_origins: np.ndarray | None = None
        for lb in (60, 96, 30, 120):
            try:
                splits = stage1_walk_forward_splits(
                    calendar,
                    lookback=lb,
                    horizon=10,
                    embargo=EMBARGO_BARS,
                    folds=DEFAULT_FOLDS,
                )
                fw = splits[fold_id - 1]
                if int(fw.test_end_idx.size) >= t_test:
                    test_origins = np.asarray(fw.test_end_idx[:t_test] - 1, dtype=np.int64)
                    break
            except (ValueError, IndexError):
                continue
        if test_origins is not None and int(test_origins.max()) < len(calendar):
            dates = np.asarray([calendar[int(idx)].strftime("%Y-%m-%d") for idx in test_origins], dtype=str)
        else:
            tail_cal = calendar[-t_test:] if len(calendar) >= t_test else pd.bdate_range("2022-01-03", periods=t_test)
            dates = np.asarray([d.strftime("%Y-%m-%d") for d in tail_cal], dtype=str)
        return dates, tickers, test_origins

    dates = np.asarray([d.strftime("%Y-%m-%d") for d in pd.bdate_range("2022-01-03", periods=t_test)], dtype=str)
    tickers = np.asarray([f"T{i:03d}" for i in range(n_tickers)], dtype=str)
    return dates, tickers, None


def _extract_news_counts(
    text_bags_path: Path | None,
    t_test: int,
    n_tickers: int,
    test_origins: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (news_count[T_test, N] int32, day_has_news[T_test, N] bool)."""
    news_count = np.zeros((t_test, n_tickers), dtype=np.int32)
    if text_bags_path is None or not text_bags_path.is_file():
        return news_count, news_count > 0

    with np.load(text_bags_path, allow_pickle=False) as bag:
        if "msg_count" in bag:
            mc = np.asarray(bag["msg_count"], dtype=np.int32)
        elif "cell_to_slot" in bag and "slot_msg_count" in bag:
            c2s = np.asarray(bag["cell_to_slot"], dtype=np.int64)
            smc = np.asarray(bag["slot_msg_count"], dtype=np.int32)
            mc = np.zeros_like(c2s, dtype=np.int32)
            valid = c2s >= 0
            mc[valid] = smc[c2s[valid]]
        else:
            return news_count, news_count > 0

        if mc.ndim == 2 and mc.shape[1] == n_tickers:
            if test_origins is not None and int(test_origins.max()) < mc.shape[0]:
                news_count = mc[test_origins]
            elif mc.shape[0] >= t_test:
                news_count = mc[-t_test:]

    return news_count.astype(np.int32, copy=False), (news_count > 0)


def export_showcase_bells(
    fold2_specs: Sequence[tuple[str, Path]],
    *,
    data_root: Path,
    ticker_set: str = "paper_clean_300",
    fold_id: int = 2,
    top_k_tickers: int = 5,
    explicit_tickers: Sequence[str] | None = None,
    text_bags_npz: Path | None = None,
    output_path: Path,
    score_scale_mode: ScoreScaleMode = "sigma",
    tail_mode: TailShiftMode = "endpoint_only",
    gamma: float = 0.0,
) -> Path:
    """Load Fold-2 predictions for selected models, calibrate with asymmetric sigma-CQR, and save compact .npz."""
    if not fold2_specs:
        raise ValueError("At least one --fold2-spec is required.")

    anchor_cache: dict[tuple[Any, ...], Any] = {}
    model_names: list[str] = []
    cal_list: list[np.ndarray] = []
    raw_list: list[np.ndarray] = []
    targets_ref: np.ndarray | None = None
    valid_ref: np.ndarray | None = None
    sigma_ref: np.ndarray | None = None

    for name, fold_dir in fold2_specs:
        folds = _load_model_folds(
            [fold_dir],
            data_root=data_root if data_root.exists() else None,
            ticker_set=ticker_set,
            score_scale_mode=score_scale_mode,
            anchor_cache=anchor_cache,
        )
        stitched = stitch_calibrated_oos_folds(
            folds,
            quantiles=STAGE1_QUANTILES,
            gamma=gamma,
            score_scale_mode=score_scale_mode,
            tail_mode=tail_mode,
        )
        model_names.append(name)
        cal_list.append(np.asarray(stitched["cal_preds"], dtype=np.float32))
        raw_list.append(np.asarray(stitched["raw_preds"], dtype=np.float32))
        if targets_ref is None:
            targets_ref = np.asarray(stitched["targets"], dtype=np.float32)
            valid_ref = np.asarray(stitched["valid_mask"], dtype=bool)
            if folds[0].sigma_test is not None:
                sig = np.asarray(folds[0].sigma_test, dtype=np.float32)
                if sig.ndim == 3:
                    sigma_ref = sig[:, :, 0]
                elif sig.ndim == 2:
                    sigma_ref = sig

    assert targets_ref is not None and valid_ref is not None
    t_fold2, n_tickers, _horizon = targets_ref.shape

    if sigma_ref is None or sigma_ref.shape != (t_fold2, n_tickers):
        # Fallback: approximate daily scale from realized h=1 target rolling std
        sigma_ref = np.zeros((t_fold2, n_tickers), dtype=np.float32)
        h1_ret = targets_ref[:, :, 0]
        for j in range(n_tickers):
            s = pd.Series(h1_ret[:, j]).rolling(20, min_periods=1).std().fillna(0.015).to_numpy()
            sigma_ref[:, j] = np.maximum(s.astype(np.float32), 1e-4)

    dates, tickers, test_origins = _extract_test_dates_and_tickers(
        data_root=data_root,
        ticker_set=ticker_set,
        fold_id=fold_id,
        t_test=t_fold2,
        n_tickers=n_tickers,
    )
    bags_path = _resolve_text_bags_path(data_root, ticker_set, fold_id, text_bags_npz)
    news_count, day_has_news = _extract_news_counts(bags_path, t_fold2, n_tickers, test_origins)

    # Select K_sel tickers
    if explicit_tickers:
        ticker_to_idx = {t: i for i, t in enumerate(tickers)}
        sel_idx = [ticker_to_idx[t] for t in explicit_tickers if t in ticker_to_idx]
        if not sel_idx:
            raise ValueError(f"None of explicit tickers {explicit_tickers} found in panel tickers.")
    else:
        k_sel = max(1, min(int(top_k_tickers), n_tickers))
        valid_frac = valid_ref.mean(axis=0)
        vol_score = np.nanstd(targets_ref[:, :, 0], axis=0)
        news_score = np.log1p(news_count.sum(axis=0).astype(np.float64)) + 1.0
        combined = np.where(valid_frac >= 0.85, vol_score * news_score, -1.0)
        sel_idx = np.argsort(combined)[::-1][:k_sel].tolist()

    sel_idx_arr = np.asarray(sel_idx, dtype=np.int64)
    cal_preds = np.stack([arr[:, sel_idx_arr, :, :] for arr in cal_list], axis=0).astype(np.float32)
    raw_preds = np.stack([arr[:, sel_idx_arr, :, :] for arr in raw_list], axis=0).astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        dates=dates,
        tickers=tickers[sel_idx_arr],
        quantiles=np.asarray(STAGE1_QUANTILES, dtype=np.float64),
        model_names=np.asarray(model_names, dtype=str),
        cal_preds=cal_preds,
        raw_preds=raw_preds,
        targets=targets_ref[:, sel_idx_arr, :].astype(np.float32),
        valid_mask=valid_ref[:, sel_idx_arr].astype(bool),
        revin_sigma=sigma_ref[:, sel_idx_arr].astype(np.float32),
        news_count=news_count[:, sel_idx_arr].astype(np.int32),
        day_has_news=day_has_news[:, sel_idx_arr].astype(bool),
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a compact (<5 MB) Fold-2 showcase .npz bundle for Fig 6."
    )
    parser.add_argument(
        "--fold2-spec",
        action="append",
        required=True,
        help="Model Fold-2 directory spec in MODEL_NAME=FOLD2_DIR format (repeatable).",
    )
    parser.add_argument("--data-root", type=Path, default=Path("Data/FNSPID"))
    parser.add_argument("--ticker-set", type=str, default="paper_clean_300")
    parser.add_argument("--fold-id", type=int, default=2)
    parser.add_argument("--top-k-tickers", type=int, default=5)
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Optional comma-separated ticker symbols to export instead of auto-selecting top-K.",
    )
    parser.add_argument("--text-bags-npz", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/figures_data/bells_fold2_s42.npz"),
    )
    parser.add_argument("--score-scale-mode", type=str, default="sigma")
    parser.add_argument("--tail-mode", type=str, default="endpoint_only")
    parser.add_argument("--gamma", type=float, default=0.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = [_parse_fold2_spec(s) for s in args.fold2_spec]
    explicit = [t.strip() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
    out = export_showcase_bells(
        specs,
        data_root=args.data_root,
        ticker_set=args.ticker_set,
        fold_id=args.fold_id,
        top_k_tickers=args.top_k_tickers,
        explicit_tickers=explicit,
        text_bags_npz=args.text_bags_npz,
        output_path=args.output,
        score_scale_mode=args.score_scale_mode,
        tail_mode=args.tail_mode,
        gamma=args.gamma,
    )
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Exported Fold-2 showcase bundle: {out} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
