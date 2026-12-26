"""Contract suite 20: Track 05 Wave 5.3B S1-C4 Tier R1 Stage 1 CPU baselines."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch

from src.data.stage1_cache import save_stage1_panel_cache
from src.models.baselines_econometric import (
    ASYM_HAR_V2_FEATURE_DIM,
    AsymHARSkewTBaseline,
    CAViaRASBaseline,
    GJRGARCHSkewTBaseline,
    GJRGARCHXSkewTBaseline,
    QRRidgeBaseline,
    _check_gjr_skewt_params,
    _filter_garch_x_var,
    build_asym_har_v2_features,
)
from src.models.baselines_tabular import LightGBMQRBaseline
from src.models.quantile_losses import STAGE1_QUANTILES
from src.training.econometric_runner import (
    ECONOMETRIC_MODELS,
    _build_revin_window_features,
    run_stage1_econometric_fold,
)

pytestmark = pytest.mark.smoke
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_econ_cli() -> Any:
    mod_name = "_test20_run_stage1_econometric"
    spec = importlib.util.spec_from_file_location(mod_name, _SCRIPTS_DIR / "run_stage1_econometric.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_panel(n_k: int = 2, seed: int = 2026) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-02", "2023-12-29")
    endo = rng.normal(0.0, 0.015, size=(len(cal), n_k, 3)).astype(np.float32)
    endo[:, :, 1:] = np.abs(endo[:, :, 1:]) + 0.005
    exo = rng.normal(0.0, 1.0, size=(len(cal), n_k, 19)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0))
    return cal, endo, exo, close, np.ones((len(cal), n_k), dtype=bool)


def test_lgbm_defaults_nonempty_svd_pca_and_nonzero_text_delta() -> None:
    default_m = LightGBMQRBaseline()
    assert default_m.n_estimators == 400
    assert default_m.num_leaves == 31
    assert default_m.text_pca_dim == 5
    assert default_m.early_stopping_rounds == 30

    rng = np.random.default_rng(7)
    n_rows, n_empty, d_txt = 240, 200, 12
    x_tr = rng.standard_normal((n_rows, 4))
    text_tr = np.zeros((n_rows, d_txt), dtype=np.float64)
    nf_tr = np.zeros((n_rows, 4), dtype=np.float64)

    # First 200 rows are empty (mc == 0); last 40 rows carry strong directional signal in text[0].
    active = np.arange(n_empty, n_rows)
    signal = rng.choice([-1.0, 1.0], size=active.size)
    text_tr[active] = rng.normal(0.0, 0.1, size=(active.size, d_txt))
    text_tr[active, 0] += 5.0 * signal
    nf_tr[active, 0] = np.log1p(2.0)
    nf_tr[active, 1] = 1.0
    nf_tr[active, 2] = np.log1p(2.0)
    nf_tr[active, 3] = np.linalg.norm(text_tr[active], axis=1)

    # Inject target signal driven by text direction on active rows.
    y_tr = rng.normal(0.0, 0.05, size=(n_rows, 3))
    y_tr[active] += (2.0 * signal)[:, None]

    mm = LightGBMQRBaseline(horizon=3, variant="multimodal", text_pca_dim=5, n_estimators=40, num_leaves=15, seed=11)
    feats = mm._fit_transform_multimodal(n_rows, text_tr, nf_tr, fit_pca=True)
    assert feats.shape == (n_rows, 4 + 5)
    # PCA mean is strictly fitted on non-empty slots (mc > 0), not diluted by 200 zeros.
    assert mm._pca_mean_ is not None and mm._pca_components_ is not None
    np.testing.assert_allclose(mm._pca_mean_, text_tr[active].mean(axis=0), atol=1e-12)
    # Empty rows must have exact zero PCA projection (no spurious -mean offset).
    np.testing.assert_allclose(feats[:n_empty, 4:], 0.0, atol=1e-12)
    assert float(np.std(feats[active, 4])) > 1.0

    # Fit multimodal and verify non-zero text prediction delta on active news rows.
    mm.fit(x_tr, y_tr, text_train=text_tr, news_feats_train=nf_tr)
    t_pos, t_neg = text_tr[active[:2]].copy(), text_tr[active[:2]].copy()
    t_pos[:, 0] = 5.0
    t_neg[:, 0] = -5.0
    p_pos = mm.predict(x_tr[active[:2]], np.full(2, 0.015), text_eval=t_pos, news_feats_eval=nf_tr[active[:2]])
    p_neg = mm.predict(x_tr[active[:2]], np.full(2, 0.015), text_eval=t_neg, news_feats_eval=nf_tr[active[:2]])
    delta = float(np.max(np.abs(p_pos - p_neg)))
    assert delta > 1e-2, f"Expected non-zero multimodal text delta, got {delta}"

    # Verify Val-1 early stopping works cleanly & backward compat when x_val is None.
    x_val = rng.standard_normal((60, 4))
    y_val = rng.normal(0.0, 1.5, size=(60, 3))
    es_m = LightGBMQRBaseline(horizon=3, variant="volmacro", n_estimators=400, num_leaves=31, early_stopping_rounds=10, seed=13)
    es_m.fit(x_tr, y_tr, x_val=x_val, y_std_val=y_val)
    assert len(es_m._best_iterations_) == len(STAGE1_QUANTILES)
    assert min(es_m._best_iterations_) < 400
    assert np.isfinite(es_m.predict(x_val[:4], np.full(4, 0.02))).all()


def test_gjr_guards_and_garch_x_filter_stability() -> None:
    assert _check_gjr_skewt_params(1e-5, 0.05, 0.08, 0.85, 6.0, -0.1) == (True, False)
    assert _check_gjr_skewt_params(1e-5, 0.05, 0.08, 0.85, 2.05, -0.1) == (False, False)
    assert _check_gjr_skewt_params(1e-5, 0.05, 0.08, 0.85, 6.0, -0.98) == (False, False)
    assert _check_gjr_skewt_params(1e-5, 0.3, 0.2, 0.8, 6.0, -0.1) == (False, True)
    assert _check_gjr_skewt_params(np.nan, 0.05, 0.08, 0.85, 6.0, -0.1)[0] is False

    # Verify _filter_garch_x_var matches scalar recurrence & clips overflow cleanly.
    rng = np.random.default_rng(5)
    r = rng.normal(0.0, 0.02, size=80)
    x = np.abs(rng.normal(0.0002, 0.0001, size=(80, 2)))
    h_vec = _filter_garch_x_var(r, x, 0.0001, 1e-5, 0.05, 0.08, 0.85, 0.1, 0.05, 4e-4, h_max=10.0)
    h_ref = np.empty_like(h_vec)
    h_ref[0] = 4e-4
    for t in range(1, r.size):
        ep = r[t - 1] - 0.0001
        h_ref[t] = min(max(1e-5 + (0.05 + 0.08 * (1.0 if r[t - 1] < 0.0 else 0.0)) * ep * ep + 0.85 * h_ref[t - 1] + 0.1 * x[t - 1, 0] + 0.05 * x[t - 1, 1], 1e-12), 10.0)
    np.testing.assert_allclose(h_vec, h_ref, rtol=1e-12, atol=1e-15)

    r_spike = r.copy()
    r_spike[10] = 1e6
    r_spike[20] = np.nan
    h_sp = _filter_garch_x_var(r_spike, x, 0.0, 1e-5, 0.05, 0.08, 0.85, 0.1, 0.05, 4e-4, h_max=1.0)
    assert np.isfinite(h_sp).all() and float(np.max(h_sp)) <= 1.0 and float(np.min(h_sp)) >= 1e-12

    q_gjr = GJRGARCHSkewTBaseline(horizon=10, min_history=120).fit_predict(rng.normal(0.0, 0.015, size=180))
    assert q_gjr.shape == (10, 15) and np.isfinite(q_gjr).all()
    q_gx = GJRGARCHXSkewTBaseline(horizon=10, min_history=40).fit_predict(r, x)
    assert q_gx.shape == (10, 15) and np.isfinite(q_gx).all()


def test_asym_har_skewt_direct_h_caviar_and_qr_ridge_l2_scaling() -> None:
    rng = np.random.default_rng(42)
    _, endo, exo, _, _ = _make_panel(n_k=2, seed=42)
    idx_tr = np.arange(60, 260, dtype=np.int64)
    idx_ev = np.arange(260, 272, dtype=np.int64)
    x_tr = build_asym_har_v2_features(endo, exo, idx_tr, lookback=60)
    x_ev = build_asym_har_v2_features(endo, exo, idx_ev, lookback=60)
    assert x_tr.shape == (200, 2, ASYM_HAR_V2_FEATURE_DIM)
    assert np.isfinite(x_tr).all() and float(np.max(np.abs(x_tr))) <= 12.0

    # Construct targets whose conditional variance grows sharply with x[..., 0] (ln_sigma).
    x_tr_f = x_tr.reshape(-1, ASYM_HAR_V2_FEATURE_DIM)
    x_ev_f = x_ev.reshape(-1, ASYM_HAR_V2_FEATURE_DIM)
    sig_tr = np.full(x_tr_f.shape[0], 0.015)
    sig_ev = np.full(x_ev_f.shape[0], 0.015)
    vol_mult = np.exp(0.4 * np.clip(x_tr_f[:, 0] - np.mean(x_tr_f[:, 0]), -2.0, 2.0))
    y_tr = rng.normal(0.0, 1.0, size=(x_tr_f.shape[0], 10)) * (sig_tr[:, None] * vol_mult[:, None] * np.sqrt(np.arange(1, 11))[None, :])

    har = AsymHARSkewTBaseline(horizon=10).fit(x_tr_f, y_tr, sig_tr)
    q_har = har.predict(x_ev_f, sig_ev)
    assert q_har.shape == (x_ev_f.shape[0], 10, len(STAGE1_QUANTILES)) and np.isfinite(q_har).all()
    assert float(np.min(np.diff(q_har, axis=-1))) >= 0.0

    # Short-history fallback works cleanly.
    har_short = AsymHARSkewTBaseline(horizon=10, min_samples=50).fit(x_tr_f[:10], y_tr[:10], sig_tr[:10])
    assert np.isfinite(har_short.predict(x_ev_f[:2], sig_ev[:2])).all()

    # Direct-h CAViaR-AS regression targets cumulative h-day returns (differs from naive sqrt(h)).
    rets = rng.normal(0.0, 0.015, size=180)
    # Add positive drift so cumulative h-day mean scales with h (not sqrt(h)).
    rets_drift = rets + 0.002
    cav = CAViaRASBaseline(horizon=5, quantiles=(0.1, 0.5, 0.9))
    rp, rn, y5 = cav._direct_h_targets(rets_drift, 5)
    assert rp.shape == rn.shape == y5.shape == (len(rets_drift) - 5,)
    np.testing.assert_allclose(y5[0], np.sum(rets_drift[1:6]), atol=1e-12)
    q_cav = cav.fit_predict(rets_drift)
    assert q_cav.shape == (5, 3) and np.isfinite(q_cav).all() and float(np.min(np.diff(q_cav, axis=-1))) >= 0.0
    # Naive sqrt(5)*q1[median] < direct-h median due to positive drift.
    assert q_cav[4, 1] > np.sqrt(5.0) * q_cav[0, 1]
    # Short history falls back cleanly.
    assert np.isfinite(cav.fit_predict(rets[:20])).all()

    # QRRidgeBaseline L2 scaling invariance across n_outputs (H=1 vs H=10).
    x_qr = rng.standard_normal((80, 4))
    y_1 = (0.5 * x_qr[:, 0] + rng.normal(0.0, 0.05, size=80))[:, None]
    y_10 = np.repeat(y_1, 10, axis=1)
    q1_m = QRRidgeBaseline(horizon=1, quantiles=(0.5,), l2_alpha=0.1, max_iter=100).fit(x_qr, y_1)
    q10_m = QRRidgeBaseline(horizon=10, quantiles=(0.5,), l2_alpha=0.1, max_iter=100).fit(x_qr, y_10)
    assert q1_m.coef_ is not None and q10_m.coef_ is not None
    np.testing.assert_allclose(q10_m.coef_[:, 0], q1_m.coef_[:, 0], rtol=5e-2, atol=5e-2)

    # _build_revin_window_features returns (features, sigmas).
    feats, sigs = _build_revin_window_features(endo, exo, np.array([100, 110]), lookback=60)
    assert feats.shape == (2, 2, 60, 22) and sigs.shape == (2, 2) and np.all(sigs > 0.0)


def test_runner_exports_val1_embargo_panel_cache_and_cli_defaults(tmp_path: Path) -> None:
    cli = _load_econ_cli()
    assert "asym_har_skew_t" in ECONOMETRIC_MODELS
    parsed = cli.build_parser().parse_args(["--model", "asym_har_skew_t"])
    assert parsed.lookback == 60
    assert parsed.panel_cache is None

    rng = np.random.default_rng(77)
    cal, endo, exo, close, trad = _make_panel(n_k=2, seed=77)
    custom_cache = tmp_path / "ood_custom_panel.npz"
    save_stage1_panel_cache(custom_cache, {
        "calendar": cal, "tickers": np.array(["OOD1", "OOD2"]),
        "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad,
    })
    txt = {"bag_embs": rng.standard_normal((len(cal), 2, 10)).astype(np.float32), "msg_count": rng.integers(0, 3, size=(len(cal), 2))}

    for mod_name, fit_mode, refit in (
        ("asym_har_skew_t", "frozen", 1),
        ("qr_ridge", "frozen", 1),
        ("lgbm_qr_multimodal", "frozen", 1),
        ("garch_x", "rolling", 5),
    ):
        out_dir = tmp_path / mod_name
        metrics = run_stage1_econometric_fold(
            mod_name, data_root=tmp_path / "unused", panel_cache=custom_cache,
            output_dir=out_dir, run_id=f"{mod_name}_ood_f3", runs_dir=tmp_path / "runs",
            ticker_set="paper", fold_id=3, lookback=60, horizon=10, min_history=40,
            qr_max_iter=15, refit_every=refit, fit_mode=fit_mode,
            max_train_windows=24, max_eval_windows=6, text_bag_cache=txt,
        )
        assert "val1_crps" in metrics and "cal_crps" in metrics
        for fname, exp_t in (
            ("val1_predictions.pt", 6),
            ("embargo_predictions.pt", 23),
            ("val2_predictions.pt", 6),
            ("test_predictions.pt", 6),
        ):
            fp = out_dir / fname
            assert fp.is_file(), f"Missing {fp} for {mod_name}"
            pt = torch.load(fp, map_location="cpu", weights_only=True)
            assert pt["preds"].shape == (exp_t, 2, 10, len(STAGE1_QUANTILES))
            assert bool(torch.isfinite(pt["preds"]).all())
            assert float(torch.min(torch.diff(pt["preds"], dim=-1)).item()) >= 0.0
        if mod_name == "garch_x":
            assert metrics["gjr_total_fits"] >= 2.0
        if mod_name == "lgbm_qr_multimodal":
            assert metrics["lgbm_mean_best_iter"] >= 1.0

    # Also test CLI --panel-cache end-to-end.
    rc = cli.main([
        "--model", "asym_har_skew_t",
        "--panel-cache", str(custom_cache),
        "--output-dir", str(tmp_path / "cli_out"),
        "--run-id", "asym_har_cli_ood",
        "--runs-dir", str(tmp_path / "runs"),
        "--fold", "3",
        "--max-train-windows", "20",
        "--max-eval-windows", "5",
    ])
    assert rc == 0
    assert (tmp_path / "cli_out" / "val1_predictions.pt").is_file()
    assert (tmp_path / "cli_out" / "embargo_predictions.pt").is_file()
