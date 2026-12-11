"""Synthetic smoke tests for Stage 1 frozen econometric protocol and sigma export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.compare_runs import load_run_summary
from scripts.run_stage1_econometric import main as econ_cli_main
from scripts.run_stage1_oos_eval import _load_model_folds
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.evaluation.oos_pipeline import (
    audit_stitched_oos_model,
    stitch_calibrated_oos_folds,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.training.econometric_runner import (
    ECONOMETRIC_FIT_MODES,
    _compute_cross_sectional_sigma,
    predict_econometric_split,
    run_stage1_econometric_fold,
)

pytestmark = pytest.mark.smoke


def _reject_json_non_finite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")


def _make_ohlcv_df(dates: pd.DatetimeIndex, *, seed: int, base_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(0.0003, 0.015, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    spread = np.abs(rng.normal(0.007, 0.003, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    volume = rng.integers(100_000, 1_500_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _build_synthetic_panel_cache(
    data_root: Path,
    *,
    tickers: tuple[str, ...] = ("AAPL", "MSFT", "NVDA"),
    fold_id: int = 1,
    ticker_set: str = "dev",
) -> Path:
    dates = pd.bdate_range("2019-01-02", "2021-12-31")
    spy_df = _make_ohlcv_df(dates, seed=10, base_price=350.0)
    rng = np.random.default_rng(11)
    vix_s = pd.Series(
        np.clip(18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(dates)))), 9.0, 80.0),
        index=dates,
        name="VIX",
    )
    ticker_frames = {
        t: _make_ohlcv_df(dates, seed=20 + i, base_price=100.0 + 15.0 * i)
        for i, t in enumerate(tickers)
    }
    panel = build_stage1_panel_arrays(
        ticker_frames,
        spy_df,
        vix_s,
        tickers,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
    )
    return save_stage1_panel_cache(
        stage1_panel_cache_path(data_root, ticker_set, fold_id), panel
    )


def _make_panel_from_returns(
    rets: np.ndarray,
    *,
    seed: int = 7,
    tradable_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n_dates, n_tickers = rets.shape
    rng = np.random.default_rng(seed)
    close_panel = 100.0 * np.exp(np.cumsum(rets.astype(np.float64), axis=0))
    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = np.abs(rng.normal(0.012, 0.003, size=(n_dates, n_tickers))).astype(
        np.float32
    )
    endo_panel[..., 2] = np.abs(rng.normal(0.011, 0.003, size=(n_dates, n_tickers))).astype(
        np.float32
    )
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    if tradable_mask is None:
        is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
        is_tradable[:, -1] = np.arange(n_dates) % 7 != 0
    else:
        is_tradable = tradable_mask.astype(bool, copy=True)
    return {
        "endo_panel": endo_panel,
        "exo_panel": exo_panel,
        "close_panel": close_panel,
        "is_tradable_panel": is_tradable,
    }


def test_fit_mode_validation() -> None:
    assert ECONOMETRIC_FIT_MODES == frozenset({"rolling", "frozen"})
    rng = np.random.default_rng(1)
    panel = _make_panel_from_returns(rng.normal(0.0, 0.015, size=(80, 2)))

    with pytest.raises(ValueError, match="Unsupported fit_mode"):
        predict_econometric_split(
            "gjr_garch",
            endo_panel=panel["endo_panel"],
            exo_panel=panel["exo_panel"],
            close_panel=panel["close_panel"],
            is_tradable_panel=panel["is_tradable_panel"],
            train_indices=np.arange(16, 45, dtype=np.int64),
            eval_indices=np.arange(50, 55, dtype=np.int64),
            lookback=16,
            horizon=5,
            fit_mode="invalid",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="non-empty 1D"):
        predict_econometric_split(
            "caviar_as",
            endo_panel=panel["endo_panel"],
            exo_panel=panel["exo_panel"],
            close_panel=panel["close_panel"],
            is_tradable_panel=panel["is_tradable_panel"],
            train_indices=np.array([], dtype=np.int64),
            eval_indices=np.arange(50, 55, dtype=np.int64),
            lookback=16,
            horizon=5,
            fit_mode="frozen",
        )


@pytest.mark.parametrize("model_name", ["gjr_garch", "caviar_as", "qr_ridge"])
@pytest.mark.parametrize(
    ("n_dates", "lookback", "train_end", "val2_start", "test_start", "min_history"),
    [
        (240, 32, 140, 165, 195, 120),  # Long series (>= 75 obs for arch backcast)
        (100, 16, 48, 60, 75, 35),  # Short series (< 75 obs to verify zero backcast leakage)
    ],
)
def test_frozen_mode_strict_causality(
    model_name: Any,
    n_dates: int,
    lookback: int,
    train_end: int,
    val2_start: int,
    test_start: int,
    min_history: int,
) -> None:
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0002, 0.014, size=(n_dates, 3))
    panel = _make_panel_from_returns(rets, seed=9)
    horizon = 10
    train_indices = np.arange(lookback, train_end + 1, dtype=np.int64)
    val2_indices = np.arange(val2_start, val2_start + 5, dtype=np.int64)
    test_indices = np.arange(test_start, test_start + 5, dtype=np.int64)

    common_kwargs: dict[str, Any] = {
        "endo_panel": panel["endo_panel"],
        "exo_panel": panel["exo_panel"],
        "close_panel": panel["close_panel"],
        "is_tradable_panel": panel["is_tradable_panel"],
        "train_indices": train_indices,
        "lookback": lookback,
        "horizon": horizon,
        "quantiles": STAGE1_QUANTILES,
        "qr_max_iter": 20,
        "min_history": min_history,
        "fit_mode": "frozen",
    }

    val2_preds, val2_targets, val2_mask = predict_econometric_split(
        model_name, eval_indices=val2_indices, **common_kwargs
    )
    test_preds, test_targets, test_mask = predict_econometric_split(
        model_name, eval_indices=test_indices, **common_kwargs
    )

    assert val2_preds.shape == (len(val2_indices), 3, horizon, len(STAGE1_QUANTILES))
    assert test_preds.shape == (len(test_indices), 3, horizon, len(STAGE1_QUANTILES))
    assert np.isfinite(val2_preds).all() and np.isfinite(test_preds).all()
    assert np.isfinite(val2_targets).all() and np.isfinite(test_targets).all()
    assert val2_mask.dtype == np.bool_ and test_mask.dtype == np.bool_
    assert np.all(val2_preds[..., :-1] <= val2_preds[..., 1:])
    assert np.all(test_preds[..., :-1] <= test_preds[..., 1:])

    # Perturbing >= cut_test must produce ZERO difference in Val-2 and earlier Test indices [:2].
    endo_pert = panel["endo_panel"].copy()
    exo_pert = panel["exo_panel"].copy()
    close_pert = panel["close_panel"].copy()
    cut_test = int(test_indices[2])
    endo_pert[cut_test:, :, :] += 0.25
    exo_pert[cut_test:, :, :] *= 5.0
    close_pert[cut_test:, :] *= 2.5

    pert_kwargs = {
        **common_kwargs,
        "endo_panel": endo_pert,
        "exo_panel": exo_pert,
        "close_panel": close_pert,
    }
    val2_pert, _, _ = predict_econometric_split(
        model_name, eval_indices=val2_indices, **pert_kwargs
    )
    test_pert, _, _ = predict_econometric_split(
        model_name, eval_indices=test_indices, **pert_kwargs
    )

    np.testing.assert_array_equal(val2_pert, val2_preds)
    np.testing.assert_array_equal(test_pert[:2], test_preds[:2])


@pytest.mark.parametrize("model_name", ["gjr_garch", "caviar_as"])
def test_frozen_vs_rolling_divergence_on_regime_shift(model_name: Any) -> None:
    rng = np.random.default_rng(101)
    n_dates, n_tickers = 260, 2
    lookback, horizon = 32, 10
    train_end = 140

    # Calm regime in Train, sharp high-volatility regime post-Train.
    rets = np.empty((n_dates, n_tickers), dtype=np.float64)
    rets[:train_end] = rng.normal(0.0002, 0.005, size=(train_end, n_tickers))
    rets[train_end:] = rng.normal(-0.001, 0.060, size=(n_dates - train_end, n_tickers))
    tradable = np.ones((n_dates, n_tickers), dtype=bool)
    panel = _make_panel_from_returns(rets, seed=102, tradable_mask=tradable)

    train_indices = np.arange(lookback, train_end + 1, dtype=np.int64)
    boundary_eval = np.array([train_end], dtype=np.int64)
    post_eval = np.arange(210, 215, dtype=np.int64)

    common_kwargs: dict[str, Any] = {
        "endo_panel": panel["endo_panel"],
        "exo_panel": panel["exo_panel"],
        "close_panel": panel["close_panel"],
        "is_tradable_panel": panel["is_tradable_panel"],
        "train_indices": train_indices,
        "lookback": lookback,
        "horizon": horizon,
        "quantiles": STAGE1_QUANTILES,
        "min_history": 100,
    }

    # Exact parity at the train_end boundary.
    b_frozen, _, _ = predict_econometric_split(
        model_name, eval_indices=boundary_eval, fit_mode="frozen", **common_kwargs
    )
    b_rolling, _, _ = predict_econometric_split(
        model_name, eval_indices=boundary_eval, fit_mode="rolling", **common_kwargs
    )
    np.testing.assert_allclose(b_frozen, b_rolling, rtol=1e-10, atol=1e-10)

    # Clear divergence after the post-train volatility shift because rolling re-fits while frozen keeps Train params.
    p_frozen, _, _ = predict_econometric_split(
        model_name, eval_indices=post_eval, fit_mode="frozen", **common_kwargs
    )
    p_rolling, _, _ = predict_econometric_split(
        model_name, eval_indices=post_eval, fit_mode="rolling", **common_kwargs
    )
    assert np.isfinite(p_frozen).all() and np.isfinite(p_rolling).all()
    assert np.all(p_frozen[..., :-1] <= p_frozen[..., 1:])
    assert float(np.max(np.abs(p_frozen - p_rolling))) > 1e-4


@pytest.mark.parametrize("model_name", ["gjr_garch", "caviar_as", "qr_ridge"])
def test_frozen_cli_sigma_export_and_oos_loader(
    model_name: str,
    tmp_path: Path,
) -> None:
    tickers = ("AAPL", "MSFT", "NVDA")
    data_root = tmp_path / "fnspid"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")

    out_dir = tmp_path / "outputs" / f"{model_name}_frozen" / "fold1"
    runs_dir = tmp_path / "runs"
    run_id = f"smoke_{model_name}_frozen_dev_fold1"

    rc = econ_cli_main(
        [
            "--model",
            model_name,
            "--fit-mode",
            "frozen",
            "--data-root",
            str(data_root),
            "--ticker-set",
            "dev",
            "--fold",
            "1",
            "--output-dir",
            str(out_dir),
            "--run-id",
            run_id,
            "--runs-dir",
            str(runs_dir),
            "--lookback",
            "32",
            "--horizon",
            "10",
            "--embargo-bars",
            "14",
            "--alpha",
            "0.10",
            "--gamma",
            "0.005",
            "--window-size",
            "40",
            "--l2-alpha",
            "0.01",
            "--qr-max-iter",
            "20",
            "--min-history",
            "120",
            "--max-train-windows",
            "160",
            "--max-eval-windows",
            "6",
        ]
    )
    assert rc == 0

    val2_bundle = torch.load(out_dir / "val2_predictions.pt", map_location="cpu", weights_only=True)
    test_bundle = torch.load(out_dir / "test_predictions.pt", map_location="cpu", weights_only=True)

    assert set(val2_bundle.keys()) == {
        "preds",
        "targets",
        "valid_mask",
        "quantiles",
        "sigma",
        "sigma_panel",
    }
    assert set(test_bundle.keys()) == {
        "preds",
        "targets",
        "valid_mask",
        "quantiles",
        "sigma",
        "sigma_panel",
    }

    for bundle in (val2_bundle, test_bundle):
        preds = bundle["preds"]
        sigma = bundle["sigma"]
        sigma_panel = bundle["sigma_panel"]
        assert preds.shape == (6, 3, 10, 15)
        assert torch.isfinite(preds).all()
        assert torch.all(preds[..., :-1] <= preds[..., 1:])
        assert sigma.shape == (6,)
        assert sigma.dtype == torch.float32
        assert torch.isfinite(sigma).all()
        assert bool((sigma > 0.0).all())
        assert sigma_panel.shape == (6, 3, 10)
        assert sigma_panel.dtype == torch.float32
        assert torch.isfinite(sigma_panel).all()
        assert bool((sigma_panel > 0.0).all())

    metrics_payload = json.loads(
        (out_dir / "metrics.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )
    assert metrics_payload["model"] == model_name
    assert metrics_payload["fit_mode"] == "frozen"

    summary_path = runs_dir / run_id / "summary.json"
    loaded_summary = load_run_summary(summary_path)
    assert loaded_summary.status_label == "OK"
    assert "fit_mode" not in loaded_summary.metrics
    assert all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in loaded_summary.metrics.values()
    )

    loaded_folds = _load_model_folds([out_dir])
    assert loaded_folds[0].sigma_cal is not None
    assert loaded_folds[0].sigma_cal.shape == (6, 3, 10)
    assert loaded_folds[0].sigma_test is not None
    assert loaded_folds[0].sigma_test.shape == (6, 3, 10)
    stitched = stitch_calibrated_oos_folds(
        loaded_folds,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        gamma=0.005,
        window_size=40,
    )
    audit = audit_stitched_oos_model(
        stitched,
        quantiles=STAGE1_QUANTILES,
        alpha=0.10,
        anchor_horizons=(1, 5, 10),
        mc_samples=40,
        seed=0,
    )
    assert math.isfinite(audit["cal_wql"])
    assert math.isfinite(audit["cal_fz0"])


def test_cross_sectional_sigma_empty_row_and_invalid_fit_mode_summary(tmp_path: Path) -> None:
    endo = np.full((20, 2, 1), 0.01, dtype=np.float32)
    valid_mask = np.array([[True, False], [False, False]], dtype=bool)
    eval_idx = np.array([10, 15], dtype=np.int64)
    sigma = _compute_cross_sectional_sigma(endo, valid_mask, eval_idx, lookback=8)
    assert sigma.shape == (2,)
    assert sigma.dtype == np.float32
    np.testing.assert_allclose(sigma, np.array([1e-6, 0.0], dtype=np.float32), atol=1e-12)

    runs_dir = tmp_path / "runs"
    with pytest.raises(ValueError, match="Unsupported fit_mode"):
        run_stage1_econometric_fold(
            "gjr_garch",
            data_root=tmp_path / "unused",
            output_dir=tmp_path / "out",
            run_id="invalid_fit_mode_test",
            runs_dir=runs_dir,
            fit_mode="bad_mode",  # type: ignore[arg-type]
        )
    assert load_run_summary(runs_dir / "invalid_fit_mode_test" / "summary.json").status_label == "FAILED"
