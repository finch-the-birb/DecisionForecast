"""Regenerate qualitative Stage 1 Fold-2 figures under canonical Level-3/v2.4 calibration.

Loads local Fold-2 neural bundles (PatchTST + MSGCA, TimeMixer + MSGCA) and optionally
Fold-2 ``gjr_garch`` ``.pt`` predictions via ``--gjr-fold2-dir``, recalibrating them with:
  pool_shrink_lambda=0.75, unified_cal_scale="ewma_shared", tail_mode="left_tail_smooth",
  gamma=0.0 (configurable via --gamma / --gamma-sweep), and optional --exclude-tickers BSV.

Falls back gracefully to legacy artifacts/figures_data/bells_fold2_s42.npz GJR-GARCH curves
only if --gjr-fold2-dir is omitted or missing.

Outputs publication-grade 300-DPI Russian figures into paper/vak_k1_ru/figures/:
  - fig_stage1_fans_10d.png
  - fig_stage1_densities.png
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.stats import norm  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts.run_stage1_oos_eval import (
    _extract_bundle_tickers,
    _filter_fold_by_keep_mask,
    _load_model_folds,
    _load_panel_tickers,
    _load_prediction_bundle,
    _parse_exclude_tickers,
    reconstruct_fold_shared_ewma_scale,
)
from src.evaluation.oos_pipeline import stitch_calibrated_oos_folds
from src.evaluation.stage1_scoring import trapezoidal_es
from src.models.quantile_losses import STAGE1_QUANTILES

OUT_DIR = Path("paper/vak_k1_ru/figures")
BELLS_NPZ = Path("artifacts/figures_data/bells_fold2_s42.npz")

NEURAL_FOLD2_MODELS: list[tuple[str, str, Path]] = [
    (
        "patchtst_msgca",
        "PatchTST + MSGCA",
        Path("artifacts/backups/workspace_pre_l3/v1_champions/patchtst_s416_L60_meanlast_msgca_paper_clean_300_fold2_s42"),
    ),
    (
        "timemixer_msgca",
        "TimeMixer + MSGCA",
        Path("artifacts/backups/workspace_pre_l3/v1_champions/timemixer_s416_L60_msgca_paper_clean_300_fold2_s42"),
    ),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    })


def reconstruct_monotone_pdf(
    quantiles: np.ndarray,
    q_values: np.ndarray,
    n_grid: int = 320,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a smooth density from quantile knots in probit coordinates.

    Uses a C2 ``CubicSpline`` over ``u = Phi^{-1}(tau)`` (eliminating the C1 PCHIP
    "M-dip" at symmetric modes such as ``N(0,1)`` and ``Student-t``), falling back to
    ``PchipInterpolator`` in probit space if an empirical knot curve would violate
    strict monotonicity on ``u_grid``.
    """
    taus = np.asarray(quantiles, dtype=np.float64)
    q_mono = np.asarray(q_values, dtype=np.float64).copy()
    for i in range(1, len(q_mono)):
        q_mono[i] = max(q_mono[i - 1] + 1e-6, q_mono[i])
    u = norm.ppf(np.clip(taus, 1e-6, 1.0 - 1e-6))
    u_grid = np.linspace(float(u[0]), float(u[-1]), n_grid)
    spline = CubicSpline(u, q_mono, bc_type="not-a-knot")
    dq_du = spline.derivative()(u_grid)
    if np.all(np.isfinite(dq_du)) and float(np.min(dq_du)) > 1e-6:
        y_grid = spline(u_grid)
    else:
        pchip = PchipInterpolator(u, q_mono)
        y_grid = pchip(u_grid)
        dq_du = pchip.derivative()(u_grid)
    pdf = norm.pdf(u_grid) / np.maximum(dq_du, 1e-8)
    return y_grid, pdf


def select_calm_and_shock_days(
    revin_sigma: np.ndarray,
    day_has_news: np.ndarray,
    valid_mask: np.ndarray,
    k_idx: int,
) -> tuple[int, int]:
    vt = np.where(valid_mask[:, k_idx])[0]
    if len(vt) == 0:
        vt = np.arange(revin_sigma.shape[0])
    calm_day = int(vt[np.argmin(revin_sigma[vt, k_idx])])
    news_vt = vt[day_has_news[vt, k_idx]]
    cand = news_vt if len(news_vt) > 0 else vt
    p92_sigma = float(np.percentile(revin_sigma[vt, k_idx], 92))
    shock_day = int(cand[np.argmin(np.abs(revin_sigma[cand, k_idx] - p92_sigma))])
    if shock_day == calm_day and len(vt) > 1:
        shock_day = int(cand[np.argmax(revin_sigma[cand, k_idx])])
    return calm_day, shock_day


def _resolve_fold_tickers(
    fdir: Path,
    fold_id: int,
    n_tickers: int,
    *,
    data_root: Path | None,
    ticker_set: str,
    anchor_cache: dict[tuple[Any, ...], Any],
) -> list[str] | None:
    te_bundle = _load_prediction_bundle(fdir / "test_predictions.pt")
    tickers = _extract_bundle_tickers(te_bundle)
    if tickers is None:
        va_bundle = _load_prediction_bundle(fdir / "val2_predictions.pt")
        tickers = _extract_bundle_tickers(va_bundle)
    if tickers is None and data_root is not None:
        tickers = _load_panel_tickers(
            data_root, ticker_set=ticker_set, fold_id=fold_id, anchor_cache=anchor_cache,
        )
    if tickers is not None and len(tickers) != n_tickers:
        raise ValueError(f"Ticker count {len(tickers)} != N={n_tickers} for {fdir}")
    return tickers


def _recalibrate_fold2_bundle(
    fdir: Path,
    *,
    gamma: float,
    pool_shrink_lambda: float,
    exclude_set: set[str],
    data_root: Path | None,
    ticker_set: str,
    shared_scale_ref: tuple[np.ndarray, np.ndarray] | None,
    anchor_cache: dict[tuple[Any, ...], Any],
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    folds = _load_model_folds(
        [fdir],
        data_root=data_root,
        ticker_set=ticker_set,
        score_scale_mode="none" if data_root is not None else "sigma",
        anchor_cache=anchor_cache,
    )
    fold = folds[0]
    n_tickers = int(fold.test_preds.shape[1])
    if shared_scale_ref is None:
        if data_root is not None:
            shared_scale_ref = reconstruct_fold_shared_ewma_scale(
                data_root,
                ticker_set=ticker_set,
                fold_id=2,
                t_val2=int(fold.val2_preds.shape[0]),
                t_test=int(fold.test_preds.shape[0]),
                n_tickers=n_tickers,
                horizon=int(fold.test_preds.shape[2]),
                fold_dir=fdir,
                anchor_cache=anchor_cache,
            )
        elif fold.sigma_cal is not None and fold.sigma_test is not None:
            shared_scale_ref = (fold.sigma_cal.copy(), fold.sigma_test.copy())
    if shared_scale_ref is None:
        raise ValueError(f"Missing sigma_cal/sigma_test in {fdir} and no shared_scale_ref or data_root provided")

    eff_shared = (shared_scale_ref[0].copy(), shared_scale_ref[1].copy())
    if exclude_set:
        f_tickers = _resolve_fold_tickers(
            fdir, fold.fold_id, n_tickers, data_root=data_root, ticker_set=ticker_set, anchor_cache=anchor_cache,
        )
        if f_tickers is None:
            raise ValueError(f"--exclude-tickers requires ticker metadata in {fdir} or --data-root")
        keep_mask = np.asarray([t not in exclude_set for t in f_tickers], dtype=bool)
        if not np.any(keep_mask):
            raise ValueError(f"Excluded all tickers in {fdir}")
        fold = _filter_fold_by_keep_mask(fold, keep_mask)
        eff_shared = (
            eff_shared[0][:, keep_mask, ...] if eff_shared[0].ndim >= 2 else eff_shared[0],
            eff_shared[1][:, keep_mask, ...] if eff_shared[1].ndim >= 2 else eff_shared[1],
        )

    stitched = stitch_calibrated_oos_folds(
        [fold],
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=float(gamma),
        window_size=250,
        calibration_mode="asymmetric_cqr_aci",
        score_scale_mode="sigma",
        tail_mode="left_tail_smooth",
        pool_shrink_lambda=float(pool_shrink_lambda),
        non_overlapping_blocks=False,
        unified_cal_scale="ewma_shared",
        shared_scale_by_fold={fold.fold_id: eff_shared},
    )
    return stitched, shared_scale_ref


def load_and_recalibrate_fold2(
    *,
    bells_npz: Path = BELLS_NPZ,
    model_dirs: Sequence[tuple[str, str, Path]] = NEURAL_FOLD2_MODELS,
    gjr_fold2_dir: Path | None = None,
    gamma: float = 0.0,
    pool_shrink_lambda: float = 0.75,
    exclude_tickers: Sequence[str] = (),
    data_root: Path | None = None,
    ticker_set: str = "paper_clean_300",
) -> dict[str, Any]:
    exclude_set = set(_parse_exclude_tickers(exclude_tickers))
    with np.load(bells_npz, allow_pickle=False) as bz:
        dates = np.asarray(bz["dates"], dtype=str)
        b_tickers = [str(t) for t in bz["tickers"]]
        b_models = [str(m) for m in bz["model_names"]]
        b_cal = np.asarray(bz["cal_preds"], dtype=np.float64)
        b_raw = np.asarray(bz["raw_preds"], dtype=np.float64)
        b_targets = np.asarray(bz["targets"], dtype=np.float64)
        b_valid = np.asarray(bz["valid_mask"], dtype=bool)
        b_sigma = np.asarray(bz["revin_sigma"], dtype=np.float64)
        b_news = np.asarray(bz["news_count"], dtype=np.int32)
        b_has_news = np.asarray(bz["day_has_news"], dtype=bool)

    idx_garch = next(i for i, m in enumerate(b_models) if "gjr_garch" in m)
    idx_old_patch = next((i for i, m in enumerate(b_models) if "patchtst" in m), None)
    idx_old_mix = next((i for i, m in enumerate(b_models) if "timemixer" in m), None)

    anchor_cache: dict[tuple[Any, ...], Any] = {}
    cal_full: dict[str, np.ndarray] = {}
    raw_full: dict[str, np.ndarray] = {}
    targets_full: np.ndarray | None = None
    shared_scale_ref: tuple[np.ndarray, np.ndarray] | None = None

    for key, _lbl, fdir in model_dirs:
        stitched, shared_scale_ref = _recalibrate_fold2_bundle(
            fdir,
            gamma=gamma,
            pool_shrink_lambda=pool_shrink_lambda,
            exclude_set=exclude_set,
            data_root=data_root,
            ticker_set=ticker_set,
            shared_scale_ref=shared_scale_ref,
            anchor_cache=anchor_cache,
        )
        cal_full[key] = np.asarray(stitched["cal_preds"], dtype=np.float64)
        raw_full[key] = np.asarray(stitched["raw_preds"], dtype=np.float64)
        if targets_full is None:
            targets_full = np.asarray(stitched["targets"], dtype=np.float64)

    gjr_recalibrated = False
    if gjr_fold2_dir is not None and (gjr_fold2_dir / "val2_predictions.pt").is_file() and (gjr_fold2_dir / "test_predictions.pt").is_file():
        stitched_g, shared_scale_ref = _recalibrate_fold2_bundle(
            gjr_fold2_dir,
            gamma=gamma,
            pool_shrink_lambda=pool_shrink_lambda,
            exclude_set=exclude_set,
            data_root=data_root,
            ticker_set=ticker_set,
            shared_scale_ref=shared_scale_ref,
            anchor_cache=anchor_cache,
        )
        cal_full["gjr_garch"] = np.asarray(stitched_g["cal_preds"], dtype=np.float64)
        raw_full["gjr_garch"] = np.asarray(stitched_g["raw_preds"], dtype=np.float64)
        gjr_recalibrated = True
        print(f"Recalibrated Fold-2 gjr_garch from {gjr_fold2_dir} (pool_shrink_lambda={pool_shrink_lambda}, gamma={gamma})")
    else:
        reason = "not supplied" if gjr_fold2_dir is None else f"missing .pt bundles in {gjr_fold2_dir}"
        print(f"WARNING: --gjr-fold2-dir {reason}; falling back to legacy gjr_garch curves from {bells_npz}")

    assert targets_full is not None
    # Match showcase tickers (NVDA, TSLA, BABA) excluding any ticker in exclude_set
    sel_names = [t for t in ("NVDA", "TSLA", "BABA") if t in b_tickers and t.upper() not in exclude_set]
    if not sel_names:
        sel_names = [t for t in b_tickers if t.upper() not in exclude_set][:3]
    b_indices = [b_tickers.index(t) for t in sel_names]
    panel_indices: list[int] = []
    for name, bi in zip(sel_names, b_indices, strict=True):
        ref_series = b_targets[:, bi, 0]
        diffs = np.nanmax(np.abs(targets_full[:, :, 0] - ref_series[:, None]), axis=0)
        best_j = int(np.argmin(diffs))
        assert diffs[best_j] < 1e-4, f"Ticker {name} match failed: min diff={diffs[best_j]}"
        panel_indices.append(best_j)
        print(f"Matched {name}: bells idx={bi} -> panel idx={best_j} (max target diff={diffs[best_j]:.2e})")

    cal_by_model = {
        "patchtst_msgca": cal_full["patchtst_msgca"][:, panel_indices, :, :],
        "timemixer_msgca": cal_full["timemixer_msgca"][:, panel_indices, :, :],
        "gjr_garch": cal_full["gjr_garch"][:, panel_indices, :, :] if gjr_recalibrated else b_cal[idx_garch][:, b_indices, :, :],
    }
    raw_by_model = {
        "patchtst_msgca": raw_full["patchtst_msgca"][:, panel_indices, :, :],
        "timemixer_msgca": raw_full["timemixer_msgca"][:, panel_indices, :, :],
        "gjr_garch": raw_full["gjr_garch"][:, panel_indices, :, :] if gjr_recalibrated else b_raw[idx_garch][:, b_indices, :, :],
    }

    quantiles = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    q05_i = int(np.argmin(np.abs(quantiles - 0.05)))
    q95_i = int(np.argmin(np.abs(quantiles - 0.95)))
    if "2022-05-19" in list(dates) and "TSLA" in sel_names:
        d_i = list(dates).index("2022-05-19")
        tsla_si = sel_names.index("TSLA")
        tsla_bi = b_tickers.index("TSLA")
        if idx_old_patch is not None and idx_old_mix is not None:
            print(
                "LEGACY unpooled TSLA 2022-05-19 PatchTST q0.95(h=9,10):",
                (100.0 * b_cal[idx_old_patch, d_i, tsla_bi, 8:10, q95_i]).round(2),
                "TimeMixer:",
                (100.0 * b_cal[idx_old_mix, d_i, tsla_bi, 8:10, q95_i]).round(2),
            )
        for mk in ("patchtst_msgca", "timemixer_msgca", "gjr_garch"):
            q95 = 100.0 * cal_by_model[mk][d_i, tsla_si, 8:10, q95_i]
            q05 = 100.0 * cal_by_model[mk][d_i, tsla_si, 8:10, q05_i]
            print(f"CANONICAL λ_pool={pool_shrink_lambda} γ={gamma} TSLA 2022-05-19 {mk}: q0.95(h=9,10)={q95.round(2)}% | q0.05(h=9,10)={q05.round(2)}%")

    return {
        "dates": dates,
        "tickers": sel_names,
        "quantiles": quantiles,
        "cal_by_model": cal_by_model,
        "raw_by_model": raw_by_model,
        "targets": b_targets[:, b_indices, :],
        "valid_mask": b_valid[:, b_indices],
        "revin_sigma": b_sigma[:, b_indices],
        "news_count": b_news[:, b_indices],
        "day_has_news": b_has_news[:, b_indices],
        "gjr_recalibrated": gjr_recalibrated,
        "gamma": float(gamma),
        "pool_shrink_lambda": float(pool_shrink_lambda),
        "excluded_tickers": list(_parse_exclude_tickers(exclude_tickers)),
    }


def plot_fans_10d(data: dict[str, Any], *, out_dir: Path = OUT_DIR, suffix: str = "") -> Path:
    dates = data["dates"]
    tickers = data["tickers"]
    quantiles = data["quantiles"]
    cal = data["cal_by_model"]
    targets = data["targets"]
    valid_mask = data["valid_mask"]
    revin_sigma = data["revin_sigma"]
    news_count = data["news_count"]
    day_has_news = data["day_has_news"]

    q05_i = int(np.argmin(np.abs(quantiles - 0.05)))
    q25_i = int(np.argmin(np.abs(quantiles - 0.25)))
    q50_i = int(np.argmin(np.abs(quantiles - 0.50)))
    q75_i = int(np.argmin(np.abs(quantiles - 0.75)))
    q95_i = int(np.argmin(np.abs(quantiles - 0.95)))

    h_axis = np.arange(0, 11)

    def pct(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], 100.0 * arr])

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 8.6), constrained_layout=True)
    tags = ("а", "б", "в", "г", "д", "е")

    for c, t_lbl in enumerate(tickers):
        calm_day, shock_day = select_calm_and_shock_days(revin_sigma, day_has_news, valid_mask, c)
        if t_lbl == "TSLA" and "2022-05-19" in list(dates):
            shock_day = list(dates).index("2022-05-19")

        for r_idx, (day_i, reg_lbl) in enumerate(((calm_day, "спокойный режим"), (shock_day, "всплеск волатильности"))):
            ax = axes[r_idx, c]
            tag = tags[r_idx * 3 + c]
            y_real = pct(targets[day_i, c, :])
            g05 = pct(cal["gjr_garch"][day_i, c, :, q05_i])
            g95 = pct(cal["gjr_garch"][day_i, c, :, q95_i])

            if c == 0:
                col = "#0072B2"
                q05 = pct(cal["patchtst_msgca"][day_i, c, :, q05_i])
                q25 = pct(cal["patchtst_msgca"][day_i, c, :, q25_i])
                q50 = pct(cal["patchtst_msgca"][day_i, c, :, q50_i])
                q75 = pct(cal["patchtst_msgca"][day_i, c, :, q75_i])
                q95 = pct(cal["patchtst_msgca"][day_i, c, :, q95_i])
                ax.fill_between(h_axis, q05, q95, color=col, alpha=0.18, label="PatchTST + MSGCA: 90% коридор")
                ax.fill_between(h_axis, q25, q75, color=col, alpha=0.35, label="PatchTST + MSGCA: 50% коридор")
                ax.plot(h_axis, q50, color=col, lw=1.7, label="PatchTST + MSGCA: медиана")
                ax.plot(h_axis, g05, color="#D55E00", lw=1.6, ls="--", label="GJR-GARCH: 90% границы")
                ax.plot(h_axis, g95, color="#D55E00", lw=1.6, ls="--")
            elif c == 1:
                col = "#009E73"
                q05 = pct(cal["timemixer_msgca"][day_i, c, :, q05_i])
                q25 = pct(cal["timemixer_msgca"][day_i, c, :, q25_i])
                q50 = pct(cal["timemixer_msgca"][day_i, c, :, q50_i])
                q75 = pct(cal["timemixer_msgca"][day_i, c, :, q75_i])
                q95 = pct(cal["timemixer_msgca"][day_i, c, :, q95_i])
                ax.fill_between(h_axis, q05, q95, color=col, alpha=0.18, label="TimeMixer + MSGCA: 90% коридор")
                ax.fill_between(h_axis, q25, q75, color=col, alpha=0.35, label="TimeMixer + MSGCA: 50% коридор")
                ax.plot(h_axis, q50, color=col, lw=1.7, label="TimeMixer + MSGCA: медиана")
                ax.plot(h_axis, g05, color="#D55E00", lw=1.6, ls="--", label="GJR-GARCH: 90% границы")
                ax.plot(h_axis, g95, color="#D55E00", lw=1.6, ls="--")
            else:
                p05 = pct(cal["patchtst_msgca"][day_i, c, :, q05_i])
                p95 = pct(cal["patchtst_msgca"][day_i, c, :, q95_i])
                p50 = pct(cal["patchtst_msgca"][day_i, c, :, q50_i])
                m05 = pct(cal["timemixer_msgca"][day_i, c, :, q05_i])
                m95 = pct(cal["timemixer_msgca"][day_i, c, :, q95_i])
                ax.fill_between(h_axis, p05, p95, color="#0072B2", alpha=0.16, label="PatchTST + MSGCA: 90%")
                ax.plot(h_axis, p50, color="#0072B2", lw=1.5)
                ax.plot(h_axis, m05, color="#009E73", lw=1.6, ls="-.", label="TimeMixer + MSGCA: 90%")
                ax.plot(h_axis, m95, color="#009E73", lw=1.6, ls="-.")
                ax.plot(h_axis, g05, color="#D55E00", lw=1.6, ls="--", label="GJR-GARCH: 90%")
                ax.plot(h_axis, g95, color="#D55E00", lw=1.6, ls="--")

            ax.plot(h_axis, y_real, color="#0F172A", lw=2.0, marker="o", markersize=3.5, zorder=5, label="Факт")
            ax.axhline(0.0, color="#94A3B8", lw=0.9, ls=":", zorder=1)

            sig_pct = 100.0 * float(revin_sigma[day_i, c])
            n_news = int(news_count[day_i, c])
            ax.set_title(
                f"({tag}) {t_lbl} — {reg_lbl}\n"
                rf"Дата: {dates[day_i]} ($\sigma = {sig_pct:.1f}$%, новостей: {n_news})",
                fontsize=10.2,
            )
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            ax.set_xlim(0, 10)
            if r_idx == 1:
                ax.set_xlabel(r"Горизонт прогноза $h$, торговые дни")
            if c == 0:
                ax.set_ylabel("Накопленная лог-доходность, %")
            if r_idx == 0:
                y_lo, y_hi = ax.get_ylim()
                span = max(1e-3, y_hi - y_lo)
                ax.set_ylim(y_lo, y_hi + 0.30 * span)
                ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)
            elif c == 1:
                y_lo, y_hi = ax.get_ylim()
                span = max(1e-3, y_hi - y_lo)
                ax.set_ylim(y_lo, y_hi + 0.24 * span)
                ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.94)
                q95_end = float(q95[-1])
                ax.annotate(
                    rf"$q_{{0.95}}(h = 10) = {q95_end:+.1f}$%",
                    xy=(10.0, q95_end),
                    xytext=(6.65, q95_end + 0.09 * span),
                    fontsize=7.7,
                    fontweight="bold",
                    color="#007A59",
                    ha="center",
                    va="bottom",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#009E73", "lw": 0.8, "alpha": 0.94},
                    arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 0.9},
                    zorder=6,
                )

    lam = float(data.get("pool_shrink_lambda", 0.75))
    gam = float(data.get("gamma", 0.0))
    fig.suptitle(
        rf"Веерные 10-дневные квантильные прогнозы после панельной калибровки ($\lambda_{{\mathrm{{pool}}}} = {lam:.2f}$, $\gamma = {gam:g}$, тестовый 2022 г.)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    out = out_dir / f"fig_stage1_fans_10d{suffix}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out} ({out.stat().st_size // 1024} KB)")
    return out


def plot_densities(data: dict[str, Any], *, out_dir: Path = OUT_DIR, suffix: str = "") -> Path:
    dates = data["dates"]
    tickers = data["tickers"]
    quantiles = data["quantiles"]
    cal = data["cal_by_model"]
    raw = data["raw_by_model"]
    targets = data["targets"]
    valid_mask = data["valid_mask"]
    revin_sigma = data["revin_sigma"]
    news_count = data["news_count"]
    day_has_news = data["day_has_news"]

    q05_i = int(np.argmin(np.abs(quantiles - 0.05)))
    row_specs = [
        (0, 0, "h = 1", ("а", "б")),   # NVDA h=1
        (1, 9, "h = 10", ("в", "г")),  # TSLA h=10
    ]
    model_specs = [
        ("patchtst_msgca", "PatchTST + MSGCA", "#0072B2", "-", 2.1),
        ("timemixer_msgca", "TimeMixer + MSGCA", "#009E73", "-.", 1.9),
        ("gjr_garch", "GJR-GARCH (фиксир.)", "#D55E00", "--", 1.9),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8), constrained_layout=True)

    for r_idx, (c_t, h_idx, h_lbl, tags) in enumerate(row_specs):
        t_lbl = tickers[c_t]
        calm_day, shock_day = select_calm_and_shock_days(revin_sigma, day_has_news, valid_mask, c_t)
        if t_lbl == "TSLA" and "2022-05-19" in list(dates):
            shock_day = list(dates).index("2022-05-19")

        for c_idx, (day_i, reg_lbl) in enumerate(((calm_day, "спокойный день"), (shock_day, "всплеск волатильности"))):
            ax = axes[r_idx, c_idx]
            tag = tags[c_idx]
            y_true_pct = 100.0 * float(targets[day_i, c_t, h_idx])
            x_lows = [y_true_pct]
            x_highs = [y_true_pct]
            max_pdf = 0.0

            for mk, mlbl, col, ls, lw in model_specs:
                q_raw = raw[mk][day_i, c_t, h_idx, :]
                y_grid, pdf = reconstruct_monotone_pdf(quantiles, q_raw)
                y_pct = 100.0 * y_grid
                pdf_pct = pdf / 100.0
                max_pdf = max(max_pdf, float(np.max(pdf_pct)))

                ax.plot(y_pct, pdf_pct, color=col, lw=lw, ls=ls, label=mlbl, zorder=4)
                x_lows.append(float(y_pct[0]))
                x_highs.append(float(y_pct[-1]))

                if mk in ("patchtst_msgca", "gjr_garch"):
                    q_cal = cal[mk][day_i, c_t, h_idx, :]
                    var_05 = 100.0 * float(q_cal[q05_i])
                    es_05 = -100.0 * float(trapezoidal_es(q_cal, quantiles=quantiles.tolist(), beta=0.05))
                    x_lows.extend([var_05, es_05])
                    if mk == "patchtst_msgca":
                        mask_tail = y_pct <= var_05
                        if np.any(mask_tail):
                            ax.fill_between(
                                y_pct[mask_tail], 0.0, pdf_pct[mask_tail],
                                color=col, alpha=0.16,
                                label="Левый хвост 5% (PatchTST)",
                            )
                        ax.axvline(var_05, color=col, ls=":", lw=1.5, alpha=0.92)
                        ax.axvline(es_05, color=col, ls="-.", lw=1.25, alpha=0.82)
                    else:
                        ax.axvline(var_05, color=col, ls=":", lw=1.35, alpha=0.85)
                        ax.axvline(es_05, color=col, ls="-.", lw=1.15, alpha=0.75)

            ax.scatter(
                [y_true_pct], [0.0],
                marker="D", s=46, color="#0F172A", zorder=6, clip_on=False,
                label=f"Факт ({y_true_pct:+.1f}%)",
            )

            x_lo = min(x_lows)
            x_hi = max(x_highs)
            pad = max(1.0, 0.06 * (x_hi - x_lo))
            ax.set_xlim(x_lo - pad, x_hi + pad)
            ax.set_ylim(0.0, max(1e-4, max_pdf * 1.24))

            sig_pct = 100.0 * float(revin_sigma[day_i, c_t])
            n_news = int(news_count[day_i, c_t])
            ax.set_title(
                f"({tag}) {t_lbl}, {h_lbl} — {reg_lbl}\n"
                rf"Дата: {dates[day_i]} ($\sigma = {sig_pct:.1f}$%, новостей: {n_news})",
                fontsize=10.3,
            )
            ax.set_xlabel("Однодневная лог-доходность, %" if h_idx == 0 else "Накопленная лог-доходность за 10 дн., %")
            if c_idx == 0:
                ax.set_ylabel("Плотность вероятности f(y)")
            handles, labels = ax.get_legend_handles_labels()
            handles.extend([
                Line2D([0], [0], color="#334155", ls=":", lw=1.5, label="5% VaR (пунктир)"),
                Line2D([0], [0], color="#334155", ls="-.", lw=1.35, label="5% ES (штрихпунктир)"),
            ])
            labels.extend(["5% VaR (пунктир)", "5% ES (штрихпунктир)"])
            ax.legend(handles=handles, labels=labels, loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle(
        "Восстановленные плотности распределения (некалиброванные квантили) и 5% VaR / ES (тестовый 2022 г.)",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    out = out_dir / f"fig_stage1_densities{suffix}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Generated {out} ({out.stat().st_size // 1024} KB)")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate qualitative Stage 1 Fold-2 figures under canonical calibration.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for generated PNG figures.")
    parser.add_argument("--bells-npz", type=Path, default=BELLS_NPZ, help="Metadata/legacy fallback NPZ path.")
    parser.add_argument("--patchtst-fold2-dir", type=Path, default=NEURAL_FOLD2_MODELS[0][2], help="Fold-2 PatchTST+MSGCA bundle dir.")
    parser.add_argument("--timemixer-fold2-dir", type=Path, default=NEURAL_FOLD2_MODELS[1][2], help="Fold-2 TimeMixer+MSGCA bundle dir.")
    parser.add_argument("--gjr-fold2-dir", type=Path, default=None, help="Optional Fold-2 gjr_garch bundle dir for canonical recalibration.")
    parser.add_argument("--gamma", type=float, default=0.0, help="ACI step size gamma (default: 0.0).")
    parser.add_argument("--gamma-sweep", default=None, help="Optional comma-separated gamma sweep (e.g. 0.0,0.005).")
    parser.add_argument("--pool-shrink-lambda", type=float, default=0.75, help="Panel conformal shrinkage lambda (default: 0.75).")
    parser.add_argument("--exclude-tickers", action="append", default=None, help="Tickers to exclude (comma-separated or repeated, e.g. BSV).")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional data root for ticker names or ewma_shared scale.")
    parser.add_argument("--ticker-set", default="paper_clean_300", help="Panel cache ticker_set name.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    model_dirs = [
        ("patchtst_msgca", "PatchTST + MSGCA", args.patchtst_fold2_dir),
        ("timemixer_msgca", "TimeMixer + MSGCA", args.timemixer_fold2_dir),
    ]
    exclude_tickers = _parse_exclude_tickers(args.exclude_tickers)
    gammas = (
        [float(x.strip()) for x in str(args.gamma_sweep).split(",") if x.strip()]
        if args.gamma_sweep
        else [float(args.gamma)]
    )
    multi = len(gammas) > 1
    for g in gammas:
        suffix = f"_g{g:g}" if multi else ""
        data = load_and_recalibrate_fold2(
            bells_npz=args.bells_npz,
            model_dirs=model_dirs,
            gjr_fold2_dir=args.gjr_fold2_dir,
            gamma=g,
            pool_shrink_lambda=float(args.pool_shrink_lambda),
            exclude_tickers=exclude_tickers,
            data_root=args.data_root,
            ticker_set=str(args.ticker_set),
        )
        plot_fans_10d(data, out_dir=args.out_dir, suffix=suffix)
        plot_densities(data, out_dir=args.out_dir, suffix=suffix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
