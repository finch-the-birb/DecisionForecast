"""Smoke tests for Sprint 4.10 Wave 1 Task 2: Data hygiene and stationary scale-free HAR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    HAR_FEATURE_DIM,
    HAR_WINDOWS,
    RobustExoScaler,
    compute_har_range_vol_panel,
    compute_stationary_har_features_panel,
)
from src.features.orthogonal_basis import EXO_MACRO_COLUMNS, EXO_TECH_COLUMNS

pytestmark = pytest.mark.smoke


def _make_positive_vol_endo_panel(
    t_len: int,
    n_tickers: int,
    *,
    seed: int = 410,
    min_abs_ret: float = 2e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic [T, N, 3] endo panel (log_ret, parkinson_vol, gk_vol) well above std_floor."""
    rng = np.random.default_rng(seed)
    rets = np.empty((t_len, n_tickers), dtype=np.float64)
    endo = np.empty((t_len, n_tickers, 3), dtype=np.float32)
    for k in range(n_tickers):
        base_vol = 0.014 * (1.0 + 0.35 * k)
        raw_r = rng.normal(0.0003, base_vol, size=t_len)
        signs = np.where(raw_r >= 0.0, 1.0, -1.0)
        r_k = signs * np.maximum(np.abs(raw_r), min_abs_ret)
        park_k = np.abs(r_k) * 0.65 + base_vol * rng.uniform(0.55, 0.85, size=t_len)
        gk_k = np.abs(r_k) * 0.52 + base_vol * rng.uniform(0.45, 0.78, size=t_len)
        rets[:, k] = r_k
        endo[:, k, 0] = r_k.astype(np.float32)
        endo[:, k, 1] = park_k.astype(np.float32)
        endo[:, k, 2] = gk_k.astype(np.float32)
    return rets, endo


def test_robust_exo_scaler_tradable_masking_and_semivar_sqrt_stabilization() -> None:
    """Verify is_tradable ignores 0-padded inactive tickers and sqrt_semivar stabilizes variance spikes."""
    rng = np.random.default_rng(4101)
    t_len, n_active, n_inactive = 120, 3, 3
    n_tickers = n_active + n_inactive
    names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    n_cols = len(names)

    rsi_idx = names.index("rsi_14")
    pctb_idx = names.index("bb_pctb_20d")
    semivar_idx = names.index("downside_semivar_20d")
    park_idx = names.index("parkinson_20d")

    active_panel = rng.normal(0.02, 0.005, size=(t_len, n_active, n_cols)).astype(np.float32)
    active_panel[..., rsi_idx] = rng.uniform(25.0, 75.0, size=(t_len, n_active)).astype(np.float32)
    active_panel[..., pctb_idx] = rng.uniform(0.1, 0.9, size=(t_len, n_active)).astype(np.float32)
    # Realistic volatility channel (~1.8e-2) vs variance-unit downside_semivar_20d (~3.2e-4)
    vol_draws = rng.uniform(0.010, 0.026, size=(t_len, n_active)).astype(np.float32)
    active_panel[..., park_idx] = vol_draws
    active_panel[..., semivar_idx] = vol_draws * vol_draws

    # Inject OOS crash spike at t=100: 5x vol jump -> 25x variance jump
    active_panel[100, 0, park_idx] = 0.090
    active_panel[100, 0, semivar_idx] = 0.090 * 0.090

    full_panel = np.zeros((t_len, n_tickers, n_cols), dtype=np.float32)
    full_panel[:, :n_active, :] = active_panel
    is_tradable = np.zeros((t_len, n_tickers), dtype=bool)
    is_tradable[:, :n_active] = True

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:80] = True

    scaler_active_only = RobustExoScaler(clip_value=None).fit(active_panel, names, train_mask)
    scaler_masked = RobustExoScaler(clip_value=None).fit(
        full_panel, names, train_mask, is_tradable=is_tradable
    )
    scaler_unmasked = RobustExoScaler(clip_value=None).fit(full_panel, names, train_mask)

    assert scaler_active_only.median_ is not None and scaler_active_only.iqr_ is not None
    assert scaler_masked.median_ is not None and scaler_masked.iqr_ is not None
    assert scaler_unmasked.median_ is not None and scaler_unmasked.iqr_ is not None

    # With is_tradable, fitted median/IQR match fitting strictly on active tickers
    np.testing.assert_allclose(scaler_masked.median_, scaler_active_only.median_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler_masked.iqr_, scaler_active_only.iqr_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        scaler_masked.transform(full_panel)[:, :n_active, :],
        scaler_active_only.transform(active_panel),
        rtol=1e-6,
        atol=1e-6,
    )

    # Without is_tradable, 50% 0.0-padded inactive tickers corrupt median_ toward 0 and distort iqr_
    park_stat_pos = scaler_masked.stat_idx_.index(park_idx)
    assert abs(scaler_unmasked.median_[park_stat_pos] - scaler_active_only.median_[park_stat_pos]) > 5e-3
    assert not np.allclose(scaler_unmasked.iqr_, scaler_active_only.iqr_, rtol=5e-2)

    # 2D train_mask [T, N] + is_tradable [T, N] and 2D values [T, C] + is_tradable [T]
    train_mask_2d = np.broadcast_to(train_mask[:, None], (t_len, n_tickers)).copy()
    scaler_masked_2d = RobustExoScaler(clip_value=None).fit(
        full_panel, names, train_mask_2d, is_tradable=is_tradable
    )
    assert scaler_masked_2d.median_ is not None and scaler_masked_2d.iqr_ is not None
    np.testing.assert_allclose(scaler_masked_2d.median_, scaler_active_only.median_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler_masked_2d.iqr_, scaler_active_only.iqr_, rtol=1e-12, atol=1e-12)

    vals_2d = full_panel[:, 0, :].copy()
    vals_2d[40:60] = 0.0
    trad_1d = np.ones(t_len, dtype=bool)
    trad_1d[40:60] = False
    scaler_2d = RobustExoScaler(clip_value=None).fit(
        vals_2d, names, train_mask, is_tradable=trad_1d
    )
    scaler_2d_ref = RobustExoScaler(clip_value=None).fit(
        vals_2d[train_mask & trad_1d], names, np.ones(int((train_mask & trad_1d).sum()), dtype=bool)
    )
    assert scaler_2d.median_ is not None and scaler_2d_ref.median_ is not None
    np.testing.assert_allclose(scaler_2d.median_, scaler_2d_ref.median_, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="is_tradable"):
        RobustExoScaler().fit(full_panel, names, train_mask, is_tradable=np.ones(t_len, dtype=bool))
    with pytest.raises(ValueError, match="is_tradable"):
        RobustExoScaler().fit(vals_2d, names, train_mask, is_tradable=is_tradable)

    # Verify sqrt_semivar scale stabilization on downside_semivar_20d
    sem_stat_pos = scaler_active_only.stat_idx_.index(semivar_idx)
    expected_sqrt_train = np.sqrt(active_panel[:80, :, semivar_idx].astype(np.float64)).reshape(-1)
    assert scaler_active_only.median_[sem_stat_pos] == pytest.approx(float(np.median(expected_sqrt_train)))
    expected_iqr = float(np.percentile(expected_sqrt_train, 75) - np.percentile(expected_sqrt_train, 25))
    assert scaler_active_only.iqr_[sem_stat_pos] == pytest.approx(expected_iqr)

    scaler_no_sqrt = RobustExoScaler(clip_value=None, sqrt_semivar=False).fit(
        active_panel, names, train_mask
    )
    z_sqrt_spike = float(scaler_active_only.transform(active_panel)[100, 0, semivar_idx])
    z_raw_spike = float(scaler_no_sqrt.transform(active_panel)[100, 0, semivar_idx])
    assert z_sqrt_spike < 0.5 * z_raw_spike

    # Signed sqrt handles negative synthetic normal inputs smoothly without NaN
    signed_panel = rng.normal(0.0, 1.0, size=(t_len, n_active, n_cols)).astype(np.float32)
    signed_out = RobustExoScaler().fit(signed_panel, names, train_mask).transform(signed_panel)
    assert np.isfinite(signed_out).all()


def test_stationary_har_exact_formulas_scale_invariance_causality_and_safety() -> None:
    """Verify exact 16D log-ratios, 3x scale invariance, strict causality, and 0-NaN safety."""
    t_len, n_tickers = 160, 3
    _, endo = _make_positive_vol_endo_panel(t_len, n_tickers, seed=4102)
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    floor = 1e-6

    har = compute_stationary_har_features_panel(endo, tradable, clip_val=6.0, std_floor=floor)
    assert har.shape == (t_len, n_tickers, HAR_FEATURE_DIM)
    assert har.dtype == np.float32
    assert np.isfinite(har).all()
    assert (har >= -6.0).all() and (har <= 6.0).all()

    # Manual check of all 16 features at t=40, k=0
    t_chk, k_chk = 40, 0
    r_series = endo[:, k_chk, 0].astype(np.float64)
    p_series = endo[:, k_chk, 1].astype(np.float64)
    g_series = endo[:, k_chk, 2].astype(np.float64)
    means: dict[int, tuple[float, float, float, float, float]] = {}
    for w in HAR_WINDOWS:
        sl = slice(max(0, t_chk - w + 1), t_chk + 1)
        means[w] = (
            max(float(g_series[sl].mean()), floor),
            max(float(p_series[sl].mean()), floor),
            float(np.abs(r_series[sl]).mean()),
            float(np.maximum(-r_series[sl], 0.0).mean()),
            float(np.maximum(r_series[sl], 0.0).mean()),
        )
    expected_16 = np.clip(
        np.array(
            [
                np.log(means[1][0] / means[22][0]),
                np.log(means[2][0] / means[22][0]),
                np.log(means[5][0] / means[22][0]),
                np.log(means[1][0] / means[5][0]),
                np.log(means[1][1] / means[22][1]),
                np.log(means[2][1] / means[22][1]),
                np.log(means[5][1] / means[22][1]),
                np.log(means[1][1] / means[5][1]),
                np.log((means[1][2] + floor) / means[22][0]),
                np.log((means[5][2] + floor) / means[22][0]),
                np.log((means[22][2] + floor) / means[22][0]),
                np.log(means[1][0] / means[1][1]),
                np.log(means[5][0] / means[5][1]),
                (means[1][3] - means[1][4]) / means[22][0],
                (means[5][3] - means[5][4]) / means[22][0],
                (means[22][3] - means[22][4]) / means[22][0],
            ],
            dtype=np.float64,
        ),
        -6.0,
        6.0,
    ).astype(np.float32)
    np.testing.assert_allclose(har[t_chk, k_chk], expected_16, rtol=1e-6, atol=1e-6)

    # (a) Exact scale invariance under 3x volatility regime scaling (while raw HAR drifts 3x)
    endo_3x = (endo.astype(np.float64) * 3.0).astype(np.float32)
    har_3x = compute_stationary_har_features_panel(endo_3x, tradable, clip_val=6.0, std_floor=floor)
    np.testing.assert_allclose(har, har_3x, rtol=1e-3, atol=4e-4)

    sigma_fixed = np.full(n_tickers, 0.02, dtype=np.float64)
    raw_har_1x = compute_har_range_vol_panel(endo, tradable, sigma_fixed)
    raw_har_3x = compute_har_range_vol_panel(endo_3x, tradable, sigma_fixed)
    assert not np.allclose(raw_har_1x, raw_har_3x, rtol=0.5)

    # (b) Strict causality: +-50.0 future corruption after t_origin leaves [:t_origin + 1] bit-identical
    for t_origin in (25, 95, 130):
        endo_pert = endo.copy()
        trad_pert = tradable.copy()
        n_fut = t_len - (t_origin + 1)
        shocks = np.where(np.arange(n_fut)[:, None, None] % 2 == 0, 50.0, -50.0).astype(np.float32)
        endo_pert[t_origin + 1 :] = shocks
        trad_pert[t_origin + 1 :, 0] = False

        har_pert = compute_stationary_har_features_panel(endo_pert, trad_pert)
        assert np.isfinite(har_pert).all()
        assert np.array_equal(har[: t_origin + 1], har_pert[: t_origin + 1])

    # (c) Safety on inactive tickers, flat-zero series, and NaN/Inf bars
    endo_edge = endo.copy()
    trad_edge = tradable.copy()
    trad_edge[:, 0] = False  # completely inactive ticker -> log(floor/floor) == 0.0
    endo_edge[:, 1, :] = 0.0  # flat zero ticker -> 0.0
    endo_edge[15:25, 2, :] = np.nan
    endo_edge[30, 2, 0] = np.inf
    endo_edge[31, 2, 0] = -np.inf
    trad_edge[40:50, 2] = False

    har_edge = compute_stationary_har_features_panel(endo_edge, trad_edge)
    assert np.isfinite(har_edge).all()
    np.testing.assert_array_equal(
        har_edge[:, 0, :], np.zeros((t_len, HAR_FEATURE_DIM), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        har_edge[:, 1, :], np.zeros((t_len, HAR_FEATURE_DIM), dtype=np.float32)
    )


def test_panel_dataset_future_missing_close_masks_is_tradable_and_har_mode_collation() -> None:
    """Verify future NaN/0.0 close_panel masks is_tradable=False and stationary HAR collation."""
    t_len, n_tickers, lookback, horizon = 90, 4, 30, 10
    rets, endo = _make_positive_vol_endo_panel(t_len, n_tickers, seed=4103)
    rng = np.random.default_rng(4104)
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, 6)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2022-01-03", periods=t_len)
    tickers = ["OK", "FUT_NAN", "FUT_ZERO", "ORIG_ZERO"]

    end_idx_a, end_idx_b = 40, 60
    # Inject future missing bars at end_idx_a + 3 for tickers 1 & 2, and origin invalid price for ticker 3
    close[end_idx_a + 3, 1] = np.nan
    close[end_idx_a + 3, 2] = 0.0
    close[end_idx_a - 1, 3] = 0.0

    ds_stat = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=[end_idx_a, end_idx_b],
        lookback=lookback,
        horizon=horizon,
        har_mode="stationary_log_ratio",
    )
    # Underlying panel array must not be mutated in-place
    assert bool(ds_stat.is_tradable_panel.all())

    loader = DataLoader(ds_stat, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert tuple(batch["har_features"].shape) == (2, n_tickers, HAR_FEATURE_DIM)
    assert batch["har_features"].dtype == torch.float32
    assert torch.isfinite(batch["har_features"]).all()
    assert torch.isfinite(batch["y"]).all()

    # Sample 0 (end_idx_a): only ticker 0 has valid p0 and valid future horizon prices
    assert batch["is_tradable"][0].tolist() == [True, False, False, False]
    expected_y0 = np.log(close[end_idx_a : end_idx_a + horizon, 0] / close[end_idx_a - 1, 0])
    np.testing.assert_allclose(batch["y"][0, 0].numpy(), expected_y0, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(batch["y"][0, 1:].numpy(), np.zeros((3, horizon), dtype=np.float32))

    # Sample 1 (end_idx_b): all 4 tickers have clean prices in [59..69] -> all True
    assert batch["is_tradable"][1].tolist() == [True, True, True, True]

    # Exact match between dataset stationary HAR and standalone precomputation at t_origin
    expected_har = compute_stationary_har_features_panel(endo, tradable)
    np.testing.assert_array_equal(batch["har_features"][0].numpy(), expected_har[end_idx_a - 1])
    np.testing.assert_array_equal(batch["har_features"][1].numpy(), expected_har[end_idx_b - 1])

    # Dataset-level zero future leakage with har_mode="stationary_log_ratio"
    endo_pert = endo.copy()
    endo_pert[end_idx_a:] = -50.0
    ds_pert = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_pert,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=[end_idx_a],
        lookback=lookback,
        horizon=horizon,
        har_mode="stationary_log_ratio",
    )
    assert torch.equal(ds_stat[0]["har_features"], ds_pert[0]["har_features"])
    assert torch.equal(ds_stat[0]["x_endo"], ds_pert[0]["x_endo"])

    with pytest.raises(ValueError, match="har_mode"):
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[end_idx_b],
            lookback=lookback,
            horizon=horizon,
            har_mode="invalid_mode",  # type: ignore[arg-type]
        )
