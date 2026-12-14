"""Contract suite 12: Econometric baselines, runner, backtests (DM/GW/Z2/MCS/CC/DQ), and OOS pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from scipy import stats  # type: ignore[import-untyped]

from src.data.stage1_cache import save_stage1_panel_cache, stage1_panel_cache_path
from src.evaluation.econometric_tests import (
    acerbi_szekely_z2,
    christoffersen_lr_cc,
    engle_manganelli_dq,
    model_confidence_set,
    panel_diebold_mariano,
    panel_giacomini_white,
)
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
)
from src.models.baselines_econometric import (
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    QRRidgeBaseline,
)
from src.models.quantile_losses import STAGE1_QUANTILES
from src.training.econometric_runner import (
    predict_econometric_split,
    run_stage1_econometric_fold,
)

pytestmark = pytest.mark.smoke


def test_gjr_garch_caviar_as_qr_ridge_and_econometric_runner(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0002, 0.016, size=180)

    q_gjr = GJRGARCHSkewTBaseline(horizon=10, min_history=120).fit_predict(rets)
    q_gjr_short = GJRGARCHSkewTBaseline(horizon=10, min_history=120).fit_predict(rets[:15])
    q_cav = CAViaRASBaseline(horizon=10).fit_predict(rets[:65])
    for arr in (q_gjr, q_gjr_short, q_cav):
        assert arr.shape == (10, len(STAGE1_QUANTILES)) and np.isfinite(arr).all()
        assert float(np.min(np.diff(arr, axis=-1))) >= 0.0

    x_tr = rng.standard_normal((24, 10, 4))
    y_tr = rng.normal(0.0, 0.02, size=(24, 10))
    qr = QRRidgeBaseline(horizon=10, max_iter=25).fit(x_tr, y_tr)
    q_qr = qr.predict(x_tr[:4])
    assert q_qr.shape == (4, 10, len(STAGE1_QUANTILES)) and float(np.min(np.diff(q_qr, axis=-1))) >= 0.0

    # Econometric runner split + full fold artifact export
    calendar = pd.bdate_range("2015-01-02", "2023-12-29")
    t_len, n_tickers = len(calendar), 2
    endo = rng.normal(0.0, 0.015, size=(t_len, n_tickers, 3)).astype(np.float32)
    endo[:, :, 1:] = np.abs(endo[:, :, 1:])
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, 19)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0))
    trad = np.ones((t_len, n_tickers), dtype=bool)

    preds, targets, valid = predict_econometric_split(
        "qr_ridge", endo_panel=endo[:160], exo_panel=exo[:160], close_panel=close[:160],
        is_tradable_panel=trad[:160], train_indices=np.arange(60, 90), eval_indices=np.array([120, 125]),
        lookback=60, horizon=10, qr_max_iter=15,
    )
    assert preds.shape == (2, 2, 10, 15) and targets.shape == (2, 2, 10) and valid.shape == (2, 2)

    cache_p = stage1_panel_cache_path(tmp_path / "data", "dev", 3)
    save_stage1_panel_cache(cache_p, {
        "calendar": calendar, "tickers": np.array(["AAPL", "MSFT"]),
        "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad,
    })
    fold_metrics = run_stage1_econometric_fold(
        "qr_ridge", data_root=tmp_path / "data", output_dir=tmp_path / "econ_out",
        run_id="qr_ridge_dev_fold3", runs_dir=tmp_path / "runs", ticker_set="dev", fold_id=3,
        lookback=60, horizon=10, qr_max_iter=15, max_train_windows=25, max_eval_windows=8,
    )
    assert "cal_crps" in fold_metrics and "cal_fz0" in fold_metrics
    assert (tmp_path / "runs" / "qr_ridge_dev_fold3" / "summary.json").is_file()
    assert (tmp_path / "econ_out" / "test_predictions.pt").is_file()


def test_econometric_hypothesis_tests_and_oos_stitching_pipeline(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    t_days, n_assets = 80, 4
    loss_good = rng.uniform(0.01, 0.03, size=(t_days, n_assets))
    loss_bad = loss_good + 0.025 + rng.uniform(0.0, 0.005, size=(t_days, n_assets))
    valid_2d = np.ones((t_days, n_assets), dtype=bool)

    dm = panel_diebold_mariano(loss_good, loss_bad, horizon=5, valid_mask=valid_2d)
    gw = panel_giacomini_white(loss_good, loss_bad, instruments=rng.standard_normal(t_days), horizon=5, valid_mask=valid_2d)
    assert dm["statistic"] < 0.0 and dm["p_value"] < 0.01
    assert gw["statistic"] > 0.0 and gw["p_value"] < 0.01

    mcs = model_confidence_set({"m_best": loss_good, "m_tie": loss_good + 1e-4, "m_bad": loss_bad}, alpha=0.10, horizon=5, n_boot=200, seed=7)
    assert "m_best" in mcs["mcs_names"] and "m_bad" not in mcs["mcs_names"]

    y_1d = rng.normal(0.0, 0.02, size=250)
    var_5 = np.full(250, 0.02 * float(stats.norm.ppf(0.05)))
    es_5 = np.full(250, 0.02 * float(stats.norm.pdf(stats.norm.ppf(0.05)) / 0.05))
    hits = (y_1d < var_5)
    z2 = acerbi_szekely_z2(y_1d, var_5, es_5, beta=0.05, horizon=1)
    cc = christoffersen_lr_cc(hits, beta=0.05)
    dq = engle_manganelli_dq(hits, forecast_var=var_5, beta=0.05, n_lags=4)
    assert 0.0 <= z2["p_value"] <= 1.0 and z2["p_value"] > 0.05
    assert 0.0 <= cc["p_value"] <= 1.0 and 0.0 <= dq["p_value"] <= 1.0

    # Stitched OOS evaluation pipeline across 2 folds & 2 models
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)

    def _make_fold(fid: int, scale_mult: float, seed: int) -> FoldPredictions:
        r = np.random.default_rng(seed)
        sig_v, sig_t = np.full((16, 3, 10), 0.02), np.full((16, 3, 10), 0.02)
        yv, yt = r.normal(0.0, 0.02, size=(16, 3, 10)), r.normal(0.0, 0.02, size=(16, 3, 10))
        qv = (scale_mult * sig_v[..., None]) * z_q[None, None, None, :]
        qt = (scale_mult * sig_t[..., None]) * z_q[None, None, None, :]
        mv = np.ones((16, 3), dtype=bool)
        return FoldPredictions(
            fold_id=fid, val2_preds=qv, val2_targets=yv, val2_valid=mv,
            test_preds=qt, test_targets=yt, test_valid=mv,
            msg_vol_test=r.uniform(0.0, 2.0, size=16), sigma_test=sig_t, sigma_cal=sig_v,
        )

    stitched_ref = stitch_calibrated_oos_folds(
        [_make_fold(1, 1.0, 10), _make_fold(2, 1.0, 20)],
        calibration_mode="asymmetric_cqr_aci", score_scale_mode="sigma", tail_mode="endpoint_only",
    )
    stitched_alt = stitch_calibrated_oos_folds(
        [_make_fold(1, 1.8, 10), _make_fold(2, 1.8, 20)],
        calibration_mode="asymmetric_cqr_aci", score_scale_mode="sigma", tail_mode="endpoint_only",
    )
    assert stitched_ref["cal_preds"].shape == (32, 3, 10, 15)

    report, summary_p = run_oos_evaluation_and_emit_summary(
        "oos_smoke_s42", {"ref_model": stitched_ref, "wide_model": stitched_alt},
        reference_model="ref_model", runs_dir=tmp_path / "oos_runs",
        mc_samples=100, n_boot=100, seed=42, tail_mode="endpoint_only",
    )
    assert summary_p.is_file() and (tmp_path / "oos_runs" / "oos_smoke_s42" / "oos_report.json").is_file()
    assert "ref_model" in report["models"] and "wide_model" in report["pairwise"]
