"""Contract suite 15: Level 3 NW94/HLN HAC, panel-shrunk CQR, per-fold/Basel OOS, CPU baselines, and FNSPID stats."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

import src.evaluation as ev
from src.data.stage1_cache import (
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.models import GJRGARCHXSkewTBaseline, LightGBMQRBaseline
from src.models.quantile_losses import STAGE1_QUANTILES
from src.training.econometric_runner import run_stage1_econometric_fold

pytestmark = pytest.mark.smoke
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script_mod(filename: str) -> Any:
    mod_name = f"_test15_{Path(filename).stem}"
    spec = importlib.util.spec_from_file_location(mod_name, _SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_panel_fixture(n_k: int, seed: int) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-02", "2023-12-29")
    endo = rng.normal(0.0, 0.015, size=(len(cal), n_k, 3)).astype(np.float32)
    endo[:, :, 1:] = np.abs(endo[:, :, 1:])
    exo = rng.normal(0.0, 1.0, size=(len(cal), n_k, 19)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0))
    return cal, endo, exo, close, np.ones((len(cal), n_k), dtype=bool)


def test_nw94_auto_hac_lags_and_hln_finite_sample_scaling() -> None:
    rng = np.random.default_rng(2026)
    t_days, n_assets, phi = 725, 4, 0.78
    eps = rng.normal(0.0, 0.02, size=t_days)
    ar1 = np.empty(t_days, dtype=np.float64)
    ar1[0] = eps[0]
    for t in range(1, t_days):
        ar1[t] = phi * ar1[t - 1] + eps[t]
    loss_b = rng.uniform(0.02, 0.04, size=(t_days, n_assets))
    loss_a, valid = loss_b + 0.004 + ar1[:, None], np.ones((t_days, n_assets), dtype=bool)

    dm_auto = ev.panel_diebold_mariano(loss_a, loss_b, horizon=1, valid_mask=valid, hac_mode="auto_nw94", hln_adjust=True)
    dm_raw_h0 = ev.panel_diebold_mariano(loss_a, loss_b, horizon=1, valid_mask=valid, hac_mode="horizon_minus_1", hln_adjust=False)
    dm_h5 = ev.panel_diebold_mariano(loss_a, loss_b, horizon=5, valid_mask=valid, hac_mode="auto_nw94", hln_adjust=True)

    assert dm_auto["lags"] >= 5.0 and dm_raw_h0["lags"] == 0.0
    assert dm_auto["hln_factor"] == pytest.approx(math.sqrt((t_days - 1.0) / float(t_days)))
    assert abs(dm_auto["statistic"]) == pytest.approx(abs(dm_auto["dm_raw_statistic"]) * dm_auto["hln_factor"])
    assert abs(dm_auto["statistic"]) < abs(dm_raw_h0["statistic"])
    assert 0.98 < dm_h5["hln_factor"] < dm_auto["hln_factor"] < 1.0


def test_pool_shrink_lambda_outlier_monotonicity_zero_leakage_left_tail_smooth_and_gamma_grid() -> None:
    rng = np.random.default_rng(77)
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    sig_val, sig_te = np.full((80, 7, 10), 0.02), np.full((60, 7, 10), 0.02)
    y_val, y_te = rng.normal(0.0, 0.02, size=(80, 7, 10)), rng.normal(0.0, 0.02, size=(60, 7, 10))
    q_val, q_te = (0.85 * sig_val[..., None]) * z_q, (0.85 * sig_te[..., None]) * z_q
    y_val[-8:, 0, 9] = q_val[-8:, 0, 9, 12] + 0.30  # single-ticker Val-2 tail outlier (10% of k=0, 1.4% of pool)

    etas_k0: list[float] = []
    panel_med: float | None = None
    for lam in (0.0, 0.5, 1.0):
        res = ev.calibrate_panel_asymmetric_cqr_aci(
            q_val, y_val, q_te, y_te, quantiles=STAGE1_QUANTILES, alpha=0.10, gamma=0.0, window_size=80,
            score_scale_mode="sigma", scale_cal=sig_val, scale_test=sig_te, tail_mode="left_tail_smooth", pool_shrink_lambda=lam,
        )
        assert res.quantiles_cal is not None and res.es_cal is not None
        panel_med = float(np.median(res.eta_right[0, :, 9])) if panel_med is None else panel_med
        etas_k0.append(float(res.eta_right[0, 0, 9]))
        assert 0.84 <= res.summary["picp_cal"] <= 0.97
        assert float(np.min(np.diff(res.quantiles_cal[..., :6], axis=-1))) > 1e-6

    assert panel_med is not None and abs(etas_k0[0] - panel_med) > abs(etas_k0[1] - panel_med) > abs(etas_k0[2] - panel_med)

    y_te_shock = y_te.copy()
    y_te_shock[15:, 1, 4] = -4.0  # h=5 settles earliest at test index 20
    r_base = ev.calibrate_panel_asymmetric_cqr_aci(q_val, y_val, q_te, y_te, gamma=0.02, window_size=60, pool_shrink_lambda=0.5)
    r_shk = ev.calibrate_panel_asymmetric_cqr_aci(q_val, y_val, q_te, y_te_shock, gamma=0.02, window_size=60, pool_shrink_lambda=0.5)
    assert float(np.max(np.abs(r_shk.lower_cal[:20, :, 4] - r_base.lower_cal[:20, :, 4]))) == 0.0
    assert float(np.max(np.abs(r_shk.lower_cal[20:, :, 4] - r_base.lower_cal[20:, :, 4]))) > 1e-4

    grid = ev.evaluate_aci_gamma_grid(q_val[:30], y_val[:30], q_te[:25], y_te[:25], gammas=(0.0, 0.002, 0.005, 0.01), tail_mode="left_tail_smooth")
    assert set(grid) == {"0.0", "0.002", "0.005", "0.01"} and all(math.isfinite(grid[g]["empirical_coverage"]) for g in grid)


def test_oos_stitching_ewma_shared_multiref_per_fold_basel_and_cli(tmp_path: Path) -> None:
    rng, oos_cli = np.random.default_rng(314), _load_script_mod("run_stage1_oos_eval.py")
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    cal, endo, exo, close, trad = _make_panel_fixture(n_k=3, seed=314)
    ewma_all = ev.compute_shared_ewma_calibration_scale(endo[:, :, 0].astype(np.float64), horizon=10)
    shared_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    folds_by_m: dict[str, list[ev.FoldPredictions]] = {"patchtst_msgca": [], "timemixer_msgca": [], "narrow_bad": []}

    for fid in (1, 2, 3):
        save_stage1_panel_cache(stage1_panel_cache_path(tmp_path / "data", "dev", fid), {"calendar": cal, "tickers": np.array(["AAPL", "MSFT", "NVDA"]), "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad})
        fw = stage1_walk_forward_splits(cal, horizon=10, lookback=60, folds=(DEFAULT_FOLDS[fid - 1],))[0]
        shared_by_fold[fid] = (ewma_all[fw.val2_end_idx[:18] - 1], ewma_all[fw.test_end_idx[:20] - 1])
        yv, yt = rng.normal(0.0, 0.015, size=(18, 3, 10)), rng.normal(0.0, 0.015, size=(20, 3, 10))
        vv, vt, mv = np.ones((18, 3), dtype=bool), np.ones((20, 3), dtype=bool), rng.uniform(0.1, 2.0, size=20)
        for m_name, mult in (("patchtst_msgca", 1.0), ("timemixer_msgca", 1.15), ("narrow_bad", 0.15)):
            qv, qt = (mult * 0.015) * z_q + np.zeros((18, 3, 10, 1)), (mult * 0.015) * z_q + np.zeros((20, 3, 10, 1))
            folds_by_m[m_name].append(ev.FoldPredictions(fid, qv, yv, vv, qt, yt, vt, msg_vol_test=mv))
            fdir = tmp_path / "bundles" / m_name / f"fold{fid}"
            fdir.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": torch.from_numpy(qv), "targets": torch.from_numpy(yv), "valid_mask": torch.from_numpy(vv)}, fdir / "val2_predictions.pt")
            torch.save({"preds": torch.from_numpy(qt), "targets": torch.from_numpy(yt), "valid_mask": torch.from_numpy(vt), "msg_vol": torch.from_numpy(mv)}, fdir / "test_predictions.pt")

    stitched = {m: ev.stitch_calibrated_oos_folds(fl, unified_cal_scale="ewma_shared", shared_scale_by_fold=shared_by_fold, pool_shrink_lambda=0.5, tail_mode="left_tail_smooth") for m, fl in folds_by_m.items()}
    report, _ = ev.run_oos_evaluation_and_emit_summary("r3_oos_gate", stitched, reference_model="patchtst_msgca", reference_models=["patchtst_msgca", "timemixer_msgca"], runs_dir=tmp_path / "runs", mc_samples=50, n_boot=50, seed=7, tail_mode="left_tail_smooth", hac_mode="auto_nw94")
    assert report["reference_models"] == ["patchtst_msgca", "timemixer_msgca"] and set(report["pairwise_by_reference"]) == {"patchtst_msgca", "timemixer_msgca"}
    for m in folds_by_m:
        assert set(report["per_fold"][m]) == {"fold_1_2021", "fold_2_2022", "fold_3_2023"}
        btl = report["basel_traffic_light"][m]
        assert btl["green_zone_share"] + btl["amber_zone_share"] + btl["red_zone_share"] == pytest.approx(1.0)
        assert 3.0 <= btl["mean_multiplier_k"] <= 4.0 and btl["mean_implied_capital_var"] > 0.0

    cli_specs = [arg for m in ("patchtst_msgca", "timemixer_msgca") for arg in ("--model-spec", f"{m}=" + ",".join(str(tmp_path / "bundles" / m / f"fold{f}") for f in (1, 2, 3)))]
    assert oos_cli.main(["--run-id", "r3_cli_gate", *cli_specs, "--reference-model", "patchtst_msgca", "--reference-models", "timemixer_msgca", "--runs-dir", str(tmp_path / "runs"), "--data-root", str(tmp_path / "data"), "--ticker-set", "dev", "--unified-cal-scale", "ewma_shared", "--pool-shrink-lambda", "0.5", "--non-overlapping-blocks", "--tail-mode", "left_tail_smooth", "--hac-mode", "auto_nw94", "--aci-gamma-grid", "0.0,0.005", "--mc-samples", "40", "--n-boot", "40"]) == 0
    cli_rep = json.loads((tmp_path / "runs" / "r3_cli_gate" / "oos_report.json").read_text(encoding="utf-8"))
    assert "0.005" in cli_rep["aci_gamma_grid"]["patchtst_msgca"]


def test_garch_x_telemetry_and_lightgbm_qr_cpu_baselines_under_10s(tmp_path: Path) -> None:
    t0, rng = time.perf_counter(), np.random.default_rng(99)
    gx = GJRGARCHXSkewTBaseline(horizon=10, min_history=40)
    q_gx = gx.fit_predict(rng.normal(0.0, 0.015, size=90), np.abs(rng.normal(0.0002, 0.0001, size=(90, 2))))
    assert q_gx.shape == (10, 15) and np.isfinite(q_gx).all() and gx.telemetry.total_fits == 1

    lgb = LightGBMQRBaseline(horizon=10, variant="multimodal", n_estimators=15, text_pca_dim=4).fit(rng.standard_normal((24, 6)), rng.normal(0.0, 1.0, size=(24, 10)), text_train=rng.standard_normal((24, 8)))
    q_lgb = lgb.predict(rng.standard_normal((4, 6)), np.full(4, 0.015), text_eval=rng.standard_normal((4, 8)))
    assert q_lgb.shape == (4, 10, 15) and float(np.min(np.diff(q_lgb, axis=-1))) >= 0.0

    cal, endo, exo, close, trad = _make_panel_fixture(n_k=2, seed=99)
    save_stage1_panel_cache(stage1_panel_cache_path(tmp_path / "data", "dev", 3), {"calendar": cal, "tickers": np.array(["AAPL", "MSFT"]), "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad})
    txt = {"bag_embs": rng.standard_normal((len(cal), 2, 12)).astype(np.float32), "msg_count": rng.integers(0, 3, size=(len(cal), 2))}

    for mod_name in ("garch_x", "lgbm_qr_volmacro", "lgbm_qr_multimodal"):
        m = run_stage1_econometric_fold(mod_name, data_root=tmp_path / "data", output_dir=tmp_path / mod_name, run_id=f"{mod_name}_f3", runs_dir=tmp_path / "runs", ticker_set="dev", fold_id=3, lookback=30, horizon=10, min_history=40, fit_mode="frozen", max_train_windows=24, max_eval_windows=6, text_bag_cache=txt)
        pt = torch.load(tmp_path / mod_name / "test_predictions.pt", map_location="cpu", weights_only=True)
        assert "cal_crps" in m and pt["preds"].shape == (6, 2, 10, 15) and bool(torch.isfinite(pt["preds"]).all())
        assert float(torch.min(torch.diff(pt["preds"], dim=-1)).item()) >= 0.0
        if mod_name == "garch_x":
            assert m["gjr_total_fits"] == 2.0 and 0.0 <= m["gjr_fallback_sqrt_h_rate"] <= 1.0
    assert (time.perf_counter() - t0) < 10.0


def test_export_dataset_stats_delisting_detection_zero_news_and_tables(tmp_path: Path) -> None:
    stats_cli = _load_script_mod("export_dataset_stats.py")
    cal = pd.bdate_range("2015-01-02", "2023-12-29")
    p_dir = tmp_path / "data" / "Stock_price" / "full_history"
    p_dir.mkdir(parents=True)
    for sym, vol, end_s in (("SPY", 5e7, len(cal)), ("AAPL", 4e7, len(cal)), ("SIVB", 3e7, int(np.sum(cal <= pd.Timestamp("2022-06-30"))))):
        pd.DataFrame({"date": cal[:end_s].strftime("%Y-%m-%d"), "close": 100.0, "volume": vol}).to_csv(p_dir / f"{sym}.csv", index=False)

    oos_losses = np.column_stack([np.full(100, 0.02), np.concatenate([np.full(50, 0.02), np.full(50, 0.25)])])
    sv = stats_cli.audit_survivorship_sensitivity(p_dir, top_k=2, oos_losses=oos_losses, ticker_order=["AAPL", "SIVB"], delist_dates={"SIVB": 50})
    assert sv["delisted_or_halted_2021_2023"] == ["SIVB"] and sv["abs_delta"] == pytest.approx(0.0)

    mc = np.zeros((len(cal), 2), dtype=np.int64)
    mc[::4, 0] = 2
    save_stage1_panel_cache(stage1_panel_cache_path(tmp_path / "data", "paper_clean_300", 3), {"calendar": cal, "tickers": np.array(["AAPL", "SIVB"]), "endo_panel": np.zeros((len(cal), 2, 3), dtype=np.float32), "exo_panel": np.zeros((len(cal), 2, 19), dtype=np.float32), "close_panel": np.full((len(cal), 2), 100.0), "is_tradable_panel": np.ones((len(cal), 2), dtype=bool)})
    save_stage1_text_bag_cache(stage1_text_bag_cache_path(tmp_path / "data", "paper_clean_300", 3), {"calendar": cal, "tickers": ["AAPL", "SIVB"], "fold_id": 3, "bag_embs": np.zeros((len(cal), 2, 1, 8), dtype=np.float32), "bag_mask": (mc > 0)[..., None], "msg_count": mc})
    out_j, out_m = tmp_path / "stats.json", tmp_path / "stats.md"
    assert stats_cli.main(["--data-root", str(tmp_path / "data"), "--top-k", "2", "--benchmark-models", "--output-json", str(out_j), "--output-md", str(out_m)]) == 0
    payload = json.loads(out_j.read_text(encoding="utf-8"))
    assert payload["descriptive_stats"]["zero_news_rate_overall"] == pytest.approx(float(np.mean(mc == 0)))
    assert len(payload["model_benchmarks"]) == 15 and "SIVB" in payload["survivorship"]["delisted_or_halted_2021_2023"]
    assert "## Stage 1 Parameter & CPU Latency Benchmark" in out_m.read_text(encoding="utf-8")
