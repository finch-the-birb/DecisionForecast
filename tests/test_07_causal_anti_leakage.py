"""Contract suite 07: Causal anti-leakage across walk-forward splits, 16:00 ET news, basis, and RevIN."""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from src.data.news_binding import bind_news_to_sessions_with_timing
from src.data.selective_norm import (
    RobustExoScaler,
    compute_causal_prefix_vol_panel,
    compute_stationary_har_features_panel,
    selective_revin_stage1,
)
from src.data.walk_forward import (
    DEFAULT_FOLDS,
    EMBARGO_BARS,
    purge_bars,
    stage1_walk_forward_splits,
    walk_forward_splits,
)
from src.features.orthogonal_basis import (
    EXO_COLUMNS,
    compute_macro_exogenous,
    compute_orthogonal_basis,
)

pytestmark = pytest.mark.smoke


def _synthetic_ohlcv(dates: pd.DatetimeIndex, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=n)))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, size=n))
    vol = rng.uniform(1e6, 5e6, size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_walk_forward_splits_purge9_embargo14_zero_horizon_overlap() -> None:
    horizon, embargo, lookback = 10, 14, 60
    assert EMBARGO_BARS == 14 and purge_bars(horizon) == 9
    calendar = pd.bdate_range("2015-01-02", "2023-12-29")

    splits_4 = stage1_walk_forward_splits(calendar, horizon=horizon, embargo=embargo, lookback=lookback, folds=DEFAULT_FOLDS)
    splits_3 = walk_forward_splits(calendar, horizon=horizon, embargo=embargo, lookback=lookback, folds=DEFAULT_FOLDS)
    assert len(splits_4) == 3 and len(splits_3) == 3

    min_gap = horizon + embargo  # 24 trading bars between origin indices so [t-1, t-1+H] never overlaps
    for fw in splits_4:
        for arr in (fw.train_end_idx, fw.val1_end_idx, fw.val2_end_idx, fw.test_end_idx):
            assert arr.size > 0
            assert int(arr.min()) >= lookback and int(arr.max()) <= len(calendar) - horizon
        assert int(fw.val1_end_idx[0]) - int(fw.train_end_idx[-1]) >= min_gap
        assert int(fw.val2_end_idx[0]) - int(fw.val1_end_idx[-1]) >= min_gap
        assert int(fw.test_end_idx[0]) - int(fw.val2_end_idx[-1]) >= min_gap


def test_nyse_1600_et_causal_news_binding_after_close_and_weekend() -> None:
    # Mon Jan 6 2025, Tue Jan 7, Wed Jan 8, Thu Jan 9, Fri Jan 10, Mon Jan 13
    sessions = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"])
    # EST is UTC-5 in January (half-open session window (close_{t-1}, close_t]):
    # 0) Mon 08:00 ET (13:00Z) -> pre-open Mon (idx 0, offhours=1)
    # 1) Mon 16:00:00 ET (21:00:00Z) -> exact 16:00 ET close cutoff still in Mon (idx 0, offhours=0)
    # 2) Mon 16:00:01 ET (21:00:01Z) -> 1s after close binds strictly to Tue (idx 1, offhours=1)
    # 3) Mon 19:30 ET (Tue 00:30Z) -> after-hours binds to Tue (idx 1, offhours=1)
    # 4) Fri 16:05 ET (21:05Z) -> weekend carryover binds strictly to Mon Jan 13 (idx 5, offhours=1)
    # 5) Sun 14:00 ET (19:00Z) -> weekend carryover binds strictly to Mon Jan 13 (idx 5, offhours=1)
    # 6) Mon Jan 13 17:00 ET (22:00Z) -> after calendar end -> -1
    articles_utc = [
        "2025-01-06T13:00:00Z",
        "2025-01-06T21:00:00Z",
        "2025-01-06T21:00:01Z",
        "2025-01-07T00:30:00Z",
        "2025-01-10T21:05:00Z",
        "2025-01-12T19:00:00Z",
        "2025-01-13T22:00:00Z",
    ]
    bound, age_h, is_off = bind_news_to_sessions_with_timing(articles_utc, sessions)
    assert bound.tolist() == [0, 0, 1, 1, 5, 5, -1]
    assert is_off.tolist() == [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert float(age_h[0]) == pytest.approx(8.0, abs=1e-4)
    assert float(age_h[1]) == pytest.approx(0.0, abs=1e-4)
    assert float(age_h[2]) == pytest.approx(24.0, abs=1e-2)
    assert float(age_h[4]) > 48.0  # Friday close -> Monday close > 48h weekend carryover


def test_orthogonal_basis_and_macro_zero_future_perturbation_leakage() -> None:
    dates = pd.bdate_range("2022-01-03", periods=80)
    t_cut = 45
    ohlcv_base = _synthetic_ohlcv(dates, seed=11)
    spy_base = _synthetic_ohlcv(dates, seed=22)
    vix_base = pd.Series(18.0 + np.linspace(0.0, 6.0, len(dates)), index=dates, name="Close")

    endo_base, tech_base = compute_orthogonal_basis(ohlcv_base)
    macro_base = compute_macro_exogenous(spy_base, vix_base, dates)

    ohlcv_shock = ohlcv_base.copy()
    ohlcv_shock.iloc[t_cut + 1 :] *= 50.0
    spy_shock = spy_base.copy()
    spy_shock.iloc[t_cut + 1 :] *= 25.0
    vix_shock = vix_base.copy()
    vix_shock.iloc[t_cut + 1 :] += 500.0

    endo_shock, tech_shock = compute_orthogonal_basis(ohlcv_shock)
    macro_shock = compute_macro_exogenous(spy_shock, vix_shock, dates)

    assert float(np.max(np.abs(endo_shock.iloc[: t_cut + 1].to_numpy() - endo_base.iloc[: t_cut + 1].to_numpy()))) == 0.0
    assert float(np.max(np.abs(tech_shock.iloc[: t_cut + 1].to_numpy() - tech_base.iloc[: t_cut + 1].to_numpy()))) == 0.0
    assert float(np.max(np.abs(macro_shock.iloc[: t_cut + 1].to_numpy() - macro_base.iloc[: t_cut + 1].to_numpy()))) == 0.0


def test_selective_norm_ewma_full_har_and_robust_exo_scaler_zero_future_leakage() -> None:
    rng = np.random.default_rng(123)
    t_len, n_tickers, t_train = 90, 3, 50
    endo = np.abs(rng.normal(0.01, 0.005, size=(t_len, n_tickers, 3))).astype(np.float32)
    endo[:, :, 0] = rng.normal(0.0, 0.018, size=(t_len, n_tickers)).astype(np.float32)
    exo = rng.normal(0.0, 1.5, size=(t_len, n_tickers, len(EXO_COLUMNS))).astype(np.float32)
    exo[:, :, 5] = np.abs(exo[:, :, 5])  # downside_semivar_20d
    trad = np.ones((t_len, n_tickers), dtype=bool)
    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:t_train] = True

    vol_base = compute_causal_prefix_vol_panel(endo, trad, mode="ewma_full", ewma_span=20)
    har_base = compute_stationary_har_features_panel(endo, trad)
    sc_base = RobustExoScaler(clip_value=10.0).fit(exo, EXO_COLUMNS, train_mask, is_tradable=trad)
    exo_sc_base = sc_base.transform(exo)

    endo_shock = endo.copy()
    endo_shock[t_train:] = 1e4
    exo_shock = exo.copy()
    exo_shock[t_train:] = 1e6

    vol_shock = compute_causal_prefix_vol_panel(endo_shock, trad, mode="ewma_full", ewma_span=20)
    har_shock = compute_stationary_har_features_panel(endo_shock, trad)
    sc_shock = RobustExoScaler(clip_value=10.0).fit(exo_shock, EXO_COLUMNS, train_mask, is_tradable=trad)
    exo_sc_shock = sc_shock.transform(exo_shock)

    assert float(np.max(np.abs(vol_shock[:t_train] - vol_base[:t_train]))) == 0.0
    assert float(np.max(np.abs(har_shock[:t_train] - har_base[:t_train]))) == 0.0
    assert sc_base.median_ is not None and sc_shock.median_ is not None
    assert sc_base.iqr_ is not None and sc_shock.iqr_ is not None
    assert float(np.max(np.abs(sc_shock.median_ - sc_base.median_))) == 0.0
    assert float(np.max(np.abs(sc_shock.iqr_ - sc_base.iqr_))) == 0.0
    assert float(np.max(np.abs(exo_sc_shock[:t_train] - exo_sc_base[:t_train]))) == 0.0

    # selective_revin_stage1 leaves x_exo untouched while standardizing x_endo
    endo_norm, exo_passthrough, mu, sig = selective_revin_stage1(endo[:60, 0], exo[:60, 0], vol_mode="ewma", zero_drift_denorm=True)
    assert mu == 0.0 and sig > 0.0
    assert np.array_equal(exo_passthrough, exo[:60, 0])
    assert endo_norm.shape == (60, 3) and np.isfinite(endo_norm).all()
