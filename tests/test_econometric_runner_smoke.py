"""Synthetic smoke tests for Stage 1 causal econometric runner and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

import src.training.econometric_runner as econ_mod
from scripts.compare_runs import build_markdown_table, load_run_summary
from scripts.run_stage1_econometric import main as econ_cli_main
from scripts.run_stage1_oos_eval import _load_model_folds
from src.data.stage1_cache import (
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation.oos_pipeline import (
    audit_stitched_oos_model,
    stitch_calibrated_oos_folds,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.training.econometric_runner import (
    ECONOMETRIC_MODELS,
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


def _make_synthetic_panel_arrays(
    *,
    n_dates: int = 240,
    n_tickers: int = 3,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.014, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = np.abs(rng.normal(0.012, 0.003, size=(n_dates, n_tickers))).astype(
        np.float32
    )
    endo_panel[..., 2] = np.abs(rng.normal(0.011, 0.003, size=(n_dates, n_tickers))).astype(
        np.float32
    )
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
    is_tradable[:, -1] = np.arange(n_dates) % 7 != 0
    return {
        "endo_panel": endo_panel,
        "exo_panel": exo_panel,
        "close_panel": close_panel,
        "is_tradable_panel": is_tradable,
    }


def test_econometric_models_constant() -> None:
    assert ECONOMETRIC_MODELS == frozenset({"qr_ridge", "gjr_garch", "caviar_as"})


@pytest.mark.parametrize("model_name", ["qr_ridge", "gjr_garch", "caviar_as"])
def test_predict_econometric_split_shapes_and_causality(model_name: Any) -> None:
    panel = _make_synthetic_panel_arrays(n_dates=240, n_tickers=3, seed=17)
    lookback = 32
    horizon = 10
    train_indices = np.arange(lookback, 140, dtype=np.int64)
    val2_indices = np.arange(165, 171, dtype=np.int64)
    test_indices = np.arange(195, 201, dtype=np.int64)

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
        "min_history": 120,
        "max_history": 150,
        "refit_every": 2,
        "max_train_windows": 25,
    }

    val2_preds, val2_targets, val2_mask = predict_econometric_split(
        model_name, eval_indices=val2_indices, **common_kwargs
    )
    test_preds, test_targets, test_mask = predict_econometric_split(
        model_name, eval_indices=test_indices, **common_kwargs
    )

    assert val2_preds.shape == (len(val2_indices), 3, horizon, len(STAGE1_QUANTILES))
    assert val2_targets.shape == (len(val2_indices), 3, horizon)
    assert val2_mask.shape == (len(val2_indices), 3)
    assert val2_preds.dtype == np.float64
    assert val2_targets.dtype == np.float64
    assert val2_mask.dtype == np.bool_
    assert np.isfinite(val2_preds).all()
    assert np.isfinite(val2_targets).all()
    assert np.all(val2_preds[..., :-1] <= val2_preds[..., 1:])
    assert not bool(val2_mask[:, -1].all())

    assert test_preds.shape == (len(test_indices), 3, horizon, len(STAGE1_QUANTILES))
    assert test_targets.shape == (len(test_indices), 3, horizon)
    assert test_mask.shape == (len(test_indices), 3)
    assert np.isfinite(test_preds).all()
    assert np.isfinite(test_targets).all()
    assert np.all(test_preds[..., :-1] <= test_preds[..., 1:])

    # Strict causality: perturbing Test bars (>= min(test_indices)) must produce ZERO change
    # in Val-2 predictions, and perturbing bars >= test_indices[2] must produce ZERO change
    # at earlier Test origins [:2].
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


@pytest.mark.parametrize("model_name", ["qr_ridge", "gjr_garch", "caviar_as"])
def test_econometric_cli_fold_and_oos_loader_compatibility(
    model_name: str,
    tmp_path: Path,
) -> None:
    tickers = ("AAPL", "MSFT", "NVDA")
    data_root = tmp_path / "fnspid"
    _build_synthetic_panel_cache(data_root, tickers=tickers, fold_id=1, ticker_set="dev")

    out_dir = tmp_path / "outputs" / model_name / "fold1"
    runs_dir = tmp_path / "runs"
    run_id = f"smoke_{model_name}_dev_fold1"

    rc = econ_cli_main(
        [
            "--model",
            model_name,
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
            "--max-history",
            "150",
            "--refit-every",
            "3",
            "--max-train-windows",
            "8",
            "--max-eval-windows",
            "6",
        ]
    )
    assert rc == 0

    for fname in (
        "val2_predictions.pt",
        "test_predictions.pt",
        "calibrated_predictions.pt",
        "metrics.json",
    ):
        assert (out_dir / fname).is_file()

    val2_bundle = torch.load(out_dir / "val2_predictions.pt", map_location="cpu", weights_only=True)
    test_bundle = torch.load(out_dir / "test_predictions.pt", map_location="cpu", weights_only=True)
    cal_bundle = torch.load(
        out_dir / "calibrated_predictions.pt", map_location="cpu", weights_only=True
    )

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
    assert set(cal_bundle.keys()) == {"quantiles_cal", "lower_cal", "upper_cal", "es_cal"}

    assert val2_bundle["preds"].shape == (6, 3, 10, 15)
    assert test_bundle["preds"].shape == (6, 3, 10, 15)
    assert val2_bundle["sigma"].shape == (6,)
    assert test_bundle["sigma"].shape == (6,)
    assert val2_bundle["sigma_panel"].shape == (6, 3, 10)
    assert test_bundle["sigma_panel"].shape == (6, 3, 10)
    assert val2_bundle["sigma_panel"].dtype == torch.float32
    assert test_bundle["sigma_panel"].dtype == torch.float32
    assert torch.isfinite(val2_bundle["sigma_panel"]).all()
    assert torch.isfinite(test_bundle["sigma_panel"]).all()
    assert cal_bundle["quantiles_cal"].shape == (6, 3, 10, 15)

    # Compatibility with scripts/run_stage1_oos_eval.py::_load_model_folds
    loaded_folds = _load_model_folds([out_dir])
    assert len(loaded_folds) == 1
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

    # Compatibility with scripts/compare_runs.py and strict RFC-8259 JSON
    metrics_payload = json.loads(
        (out_dir / "metrics.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )
    assert metrics_payload["model"] == model_name
    assert metrics_payload["fold"] == 1

    summary_path = runs_dir / run_id / "summary.json"
    assert summary_path.is_file()
    json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_json_non_finite)
    loaded_summary = load_run_summary(summary_path)
    assert loaded_summary.status_label == "OK"
    assert all(
        math.isfinite(v)
        for v in loaded_summary.metrics.values()
        if isinstance(v, (int, float))
    )
    table = build_markdown_table([loaded_summary], metric_keys=["test_raw_wql", "cal_wql", "cal_fz0"])
    assert f"| {run_id} |" in table
    assert "| OK |" in table


def test_econometric_runner_fold_level_causality_and_failure_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tickers = ("AAPL", "MSFT", "NVDA")
    data_root_base = tmp_path / "fnspid_base"
    data_root_pert = tmp_path / "fnspid_pert"
    _build_synthetic_panel_cache(data_root_base, tickers=tickers, fold_id=1, ticker_set="dev")
    pert_cache_path = _build_synthetic_panel_cache(
        data_root_pert, tickers=tickers, fold_id=1, ticker_set="dev"
    )

    # Perturb Test period prices/returns in the second cache and verify Val-2 is unchanged.
    with np.load(pert_cache_path, allow_pickle=False) as npz:
        cal = pd.DatetimeIndex(pd.to_datetime(npz["calendar"])).normalize()
        fw = stage1_walk_forward_splits(
            cal, horizon=10, embargo=14, lookback=32, folds=(DEFAULT_FOLDS[0],)
        )[0]
        test_start = int(fw.test_end_idx[0])
        endo_p = np.array(npz["endo_panel"], copy=True)
        exo_p = np.array(npz["exo_panel"], copy=True)
        close_p = np.array(npz["close_panel"], copy=True)
        endo_p[test_start:] += 0.5
        exo_p[test_start:] *= 4.0
        close_p[test_start:] *= 2.0
        save_stage1_panel_cache(
            pert_cache_path,
            {
                "calendar": cal.to_numpy(dtype="datetime64[ns]"),
                "tickers": npz["tickers"],
                "endo_panel": endo_p,
                "exo_panel": exo_p,
                "close_panel": close_p,
                "is_tradable_panel": npz["is_tradable_panel"],
            },
        )

    runs_dir = tmp_path / "runs"
    out_base = tmp_path / "out_base"
    out_pert = tmp_path / "out_pert"
    run_stage1_econometric_fold(
        "qr_ridge",
        data_root=data_root_base,
        output_dir=out_base,
        run_id="causality_base",
        runs_dir=runs_dir,
        ticker_set="dev",
        fold_id=1,
        lookback=32,
        horizon=10,
        qr_max_iter=20,
        max_train_windows=8,
        max_eval_windows=5,
    )
    run_stage1_econometric_fold(
        "qr_ridge",
        data_root=data_root_pert,
        output_dir=out_pert,
        run_id="causality_pert",
        runs_dir=runs_dir,
        ticker_set="dev",
        fold_id=1,
        lookback=32,
        horizon=10,
        qr_max_iter=20,
        max_train_windows=8,
        max_eval_windows=5,
    )
    v_base = torch.load(out_base / "val2_predictions.pt", weights_only=True)["preds"]
    v_pert = torch.load(out_pert / "val2_predictions.pt", weights_only=True)["preds"]
    assert torch.equal(v_base, v_pert)

    # Missing cache -> CLI returns 1 and summary.json records status='failed'
    rc_fail = econ_cli_main(
        [
            "--model",
            "qr_ridge",
            "--data-root",
            str(tmp_path / "missing_root"),
            "--ticker-set",
            "dev",
            "--fold",
            "1",
            "--output-dir",
            str(tmp_path / "out_fail"),
            "--run-id",
            "missing_cache_fail",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc_fail == 1
    assert load_run_summary(runs_dir / "missing_cache_fail" / "summary.json").status_label == "FAILED"

    # Simulated OOM -> status='oom'
    def _raise_oom(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError("Simulated host out of memory")

    monkeypatch.setattr(econ_mod, "load_stage1_panel_cache", _raise_oom)
    with pytest.raises(MemoryError, match="out of memory"):
        run_stage1_econometric_fold(
            "gjr_garch",
            data_root=data_root_base,
            output_dir=tmp_path / "out_oom",
            run_id="oom_summary_test",
            runs_dir=runs_dir,
            ticker_set="dev",
            fold_id=1,
        )
    assert load_run_summary(runs_dir / "oom_summary_test" / "summary.json").status_label == "OOM"
