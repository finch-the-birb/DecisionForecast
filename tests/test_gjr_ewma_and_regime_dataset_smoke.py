"""Smoke tests for Sprint 4.7 Task 2: Asymmetric GJR-EWMA and regime dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    GJRParams,
    compute_gjr_ewma_window_stats,
    fit_train_gjr_ewma_baselines,
    selective_revin_stage1,
)

pytestmark = pytest.mark.smoke


def _simulate_gjr_returns(
    t_len: int,
    n_tickers: int,
    *,
    seed: int = 123,
    alpha: float = 0.06,
    gamma: float = 0.12,
    beta: float = 0.85,
    uncond_sigma: float = 0.018,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phi = alpha + 0.5 * gamma + beta
    var_bar = uncond_sigma**2
    omega = (1.0 - phi) * var_bar
    rets = np.empty((t_len, n_tickers), dtype=np.float64)
    for k in range(n_tickers):
        v = var_bar * (0.8 + 0.4 * k / max(n_tickers, 1))
        for t in range(t_len):
            eps = rng.normal(0.0, 1.0)
            r = np.sqrt(v) * eps
            rets[t, k] = r
            neg = 1.0 if r < 0.0 else 0.0
            v = omega + (alpha + gamma * neg) * (r * r) + beta * v
    return rets


def test_gjr_params_validation_and_persistence() -> None:
    p = GJRParams(alpha_arch=0.05, gamma_lev=0.08, beta_garch=0.90)
    assert p.persistence == pytest.approx(0.99, abs=1e-12)

    with pytest.raises(ValueError, match="alpha_arch"):
        GJRParams(alpha_arch=-0.01, gamma_lev=0.08, beta_garch=0.90)
    with pytest.raises(ValueError, match="gamma_lev"):
        GJRParams(alpha_arch=0.05, gamma_lev=-0.02, beta_garch=0.90)
    with pytest.raises(ValueError, match="beta_garch"):
        GJRParams(alpha_arch=0.05, gamma_lev=0.08, beta_garch=-0.01)
    with pytest.raises(ValueError, match="persistence"):
        GJRParams(alpha_arch=0.10, gamma_lev=0.10, beta_garch=0.86)
    with pytest.raises(ValueError, match="persistence"):
        GJRParams(alpha_arch=0.0, gamma_lev=0.0, beta_garch=0.0)


def test_gjr_ewma_asymmetric_leverage_response() -> None:
    base = np.full(64, 0.002, dtype=np.float64)
    shock = 0.05
    ret_pos = base.copy()
    ret_pos[-1] = shock
    ret_neg = base.copy()
    ret_neg[-1] = -shock

    params_asym = GJRParams(alpha_arch=0.05, gamma_lev=0.10, beta_garch=0.85)
    sigma_pos, prev_pos, cum_pos, reg_pos = compute_gjr_ewma_window_stats(
        ret_pos, horizon=10, sigma_train=0.015, gjr_params=params_asym
    )
    sigma_neg, prev_neg, cum_neg, reg_neg = compute_gjr_ewma_window_stats(
        ret_neg, horizon=10, sigma_train=0.015, gjr_params=params_asym
    )

    assert prev_neg == pytest.approx(prev_pos, rel=0.0, abs=0.0)
    assert sigma_neg > sigma_pos
    assert np.all(cum_neg > cum_pos)
    assert np.all(np.isfinite(reg_pos)) and np.all(np.isfinite(reg_neg))
    assert reg_pos.shape == (4,) and reg_pos.dtype == np.float32
    assert reg_neg.shape == (4,) and reg_neg.dtype == np.float32
    assert reg_neg[0] > reg_pos[0]
    assert reg_neg[1] > reg_pos[1]
    assert reg_neg[2] < 0.0 and reg_pos[2] > 0.0

    # Symmetric case (gamma_lev == 0) produces identical sigma_t and cum_sigma
    params_sym = GJRParams(alpha_arch=0.05, gamma_lev=0.0, beta_garch=0.90)
    sigma_pos_s, _, cum_pos_s, _ = compute_gjr_ewma_window_stats(
        ret_pos, horizon=10, sigma_train=0.015, gjr_params=params_sym
    )
    sigma_neg_s, _, cum_neg_s, _ = compute_gjr_ewma_window_stats(
        ret_neg, horizon=10, sigma_train=0.015, gjr_params=params_sym
    )
    assert sigma_neg_s == pytest.approx(sigma_pos_s, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(cum_neg_s, cum_pos_s, rtol=0.0, atol=1e-12)


def test_gjr_ewma_mean_reverting_term_structure() -> None:
    horizon = 10
    sigma_train = 0.02
    params = GJRParams(alpha_arch=0.06, gamma_lev=0.08, beta_garch=0.84)

    # High recent volatility => sigma_t > sigma_train => sub-sqrt(H) cumulative scaling
    high_vol_ret = np.full(64, 0.005, dtype=np.float64)
    high_vol_ret[-10:] = np.array(
        [-0.08, 0.07, -0.09, 0.06, -0.07, 0.08, -0.06, 0.07, -0.08, -0.09],
        dtype=np.float64,
    )
    sigma_hi, _, cum_hi, _ = compute_gjr_ewma_window_stats(
        high_vol_ret, horizon=horizon, sigma_train=sigma_train, gjr_params=params
    )
    assert sigma_hi > sigma_train
    assert cum_hi[0] == pytest.approx(sigma_hi, rel=1e-6, abs=1e-7)
    assert float(cum_hi[-1]) < np.sqrt(horizon) * sigma_hi

    # Quiet recent window => sigma_t < sigma_train => super-sqrt(H) cumulative scaling
    low_vol_ret = np.full(64, 0.0005, dtype=np.float64)
    sigma_lo, _, cum_lo, _ = compute_gjr_ewma_window_stats(
        low_vol_ret, horizon=horizon, sigma_train=sigma_train, gjr_params=params
    )
    assert sigma_lo < sigma_train
    assert cum_lo[0] == pytest.approx(sigma_lo, rel=1e-6, abs=1e-7)
    assert float(cum_lo[-1]) > np.sqrt(horizon) * sigma_lo


def test_strict_temporal_anti_leakage_baselines_and_dataset() -> None:
    t_len, n_tickers, d_endo, c_exo = 260, 4, 3, 6
    lookback, horizon = 64, 10
    train_last = 180

    rets = _simulate_gjr_returns(t_len, n_tickers, seed=77)
    rng = np.random.default_rng(78)
    endo_panel = np.empty((t_len, n_tickers, d_endo), dtype=np.float32)
    endo_panel[:, :, 0] = rets.astype(np.float32)
    endo_panel[:, :, 1:] = np.abs(rng.normal(0.015, 0.004, size=(t_len, n_tickers, 2))).astype(
        np.float32
    )
    exo_panel = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    is_tradable_panel = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2020-01-02", periods=t_len)
    tickers = [f"T{k}" for k in range(n_tickers)]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:train_last] = True

    sigma_train_clean, gjr_params_clean = fit_train_gjr_ewma_baselines(
        endo_panel,
        is_tradable_panel,
        train_mask,
        fit_gjr_params=True,
    )
    assert sigma_train_clean.shape == (n_tickers,)
    assert sigma_train_clean.dtype == np.float64
    assert np.isfinite(sigma_train_clean).all() and (sigma_train_clean >= 1e-4).all()
    assert isinstance(gjr_params_clean, GJRParams)

    # Perturb all rows >= train_last by +500.0
    endo_pert = endo_panel.copy()
    endo_pert[train_last:, :, :] += 500.0

    sigma_train_pert, gjr_params_pert = fit_train_gjr_ewma_baselines(
        endo_pert,
        is_tradable_panel,
        train_mask,
        fit_gjr_params=True,
    )
    np.testing.assert_array_equal(sigma_train_clean, sigma_train_pert)
    assert gjr_params_clean == gjr_params_pert

    sample_indices = np.array([lookback, 100, 140, train_last], dtype=np.int64)
    ds_clean = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable_panel,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode="gjr_ewma",
        sigma_train_per_ticker=sigma_train_clean,
        gjr_params=gjr_params_clean,
    )
    ds_pert = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_pert,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable_panel,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode="gjr_ewma",
        sigma_train_per_ticker=sigma_train_pert,
        gjr_params=gjr_params_pert,
    )

    for idx in range(len(sample_indices)):
        item_clean = ds_clean[idx]
        item_pert = ds_pert[idx]
        for key in ("x_endo", "gjr_cum_sigma", "regime_stats", "revin_sigma"):
            assert torch.equal(item_clean[key], item_pert[key]), (
                f"Leakage detected for key={key} at sample_idx={sample_indices[idx]}"
            )


def test_fit_train_baselines_fallbacks_and_insufficient_obs() -> None:
    t_len, n_tickers, d_endo = 30, 3, 2
    rng = np.random.default_rng(9)
    endo = rng.normal(0.0, 0.02, size=(t_len, n_tickers, d_endo)).astype(np.float32)
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    tradable[1:, 2] = False  # Ticker 2 has only 1 valid obs (< 2)
    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:20] = True

    default_p = GJRParams(alpha_arch=0.04, gamma_lev=0.06, beta_garch=0.88)
    sigma_train, params = fit_train_gjr_ewma_baselines(
        endo, tradable, train_mask, default_params=default_p
    )
    # Ticker 2 gets median of tickers 0 and 1
    expected_median = float(np.median(sigma_train[:2]))
    assert sigma_train[2] == pytest.approx(expected_median, rel=1e-12, abs=1e-12)
    # Total valid obs = 20 + 20 + 1 = 41 < 100 => returns default_params
    assert params == default_p

    # All tickers < 2 valid obs => 0.015 fallback
    tradable_none = np.zeros((t_len, n_tickers), dtype=bool)
    sigma_fb, params_fb = fit_train_gjr_ewma_baselines(
        endo, tradable_none, train_mask, default_params=default_p
    )
    np.testing.assert_allclose(sigma_fb, np.full(n_tickers, 0.015), rtol=0.0, atol=1e-12)
    assert params_fb == default_p


@pytest.mark.parametrize("vol_mode", ["window_std", "ewma", "gjr_ewma"])
@pytest.mark.parametrize("with_sigma_train", [False, True])
def test_panel_dataset_batch_shapes_dtypes_and_finiteness(
    vol_mode: str,
    with_sigma_train: bool,
) -> None:
    t_len, n_tickers, d_endo, c_exo = 140, 4, 3, 8
    lookback, horizon = 48, 10
    rets = _simulate_gjr_returns(t_len, n_tickers, seed=314)
    rng = np.random.default_rng(315)
    endo_panel = np.empty((t_len, n_tickers, d_endo), dtype=np.float32)
    endo_panel[:, :, 0] = rets.astype(np.float32)
    endo_panel[:, :, 1:] = np.abs(rng.normal(0.015, 0.004, size=(t_len, n_tickers, 2))).astype(
        np.float32
    )
    exo_panel = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    is_tradable_panel = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2021-01-04", periods=t_len)
    tickers = [f"ASSET{k}" for k in range(n_tickers)]

    sigma_train: np.ndarray | None = None
    gjr_params: GJRParams | None = None
    if with_sigma_train:
        train_mask = np.zeros(t_len, dtype=bool)
        train_mask[:100] = True
        sigma_train, gjr_params = fit_train_gjr_ewma_baselines(
            endo_panel, is_tradable_panel, train_mask
        )

    sample_indices = np.array([48, 60, 75, 90], dtype=np.int64)
    ds = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable_panel,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode=vol_mode,  # type: ignore[arg-type]
        sigma_train_per_ticker=sigma_train,
        gjr_params=gjr_params,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert batch["gjr_cum_sigma"].shape == (2, n_tickers, horizon)
    assert batch["gjr_cum_sigma"].dtype == torch.float32
    assert batch["regime_stats"].shape == (2, n_tickers, 4)
    assert batch["regime_stats"].dtype == torch.float32
    assert batch["revin_sigma"].shape == (2, n_tickers)
    assert batch["revin_sigma"].dtype == torch.float32
    assert torch.all(batch["gjr_cum_sigma"] > 0.0)
    for key, val in batch.items():
        if val.is_floating_point():
            assert torch.isfinite(val).all(), f"Non-finite values in batch[{key!r}]"

    # Consistency with selective_revin_stage1 for ticker 0 on item 0
    end_idx = int(batch["date_idx"][0].item())
    start_idx = end_idx - lookback
    endo_ref, _, mu_ref, sigma_ref = selective_revin_stage1(
        endo_panel[start_idx:end_idx, 0, :],
        exo_panel[start_idx:end_idx, 0, :],
        vol_mode=vol_mode,  # type: ignore[arg-type]
        sigma_train=float(sigma_train[0]) if sigma_train is not None else None,
        gjr_params=gjr_params,
    )
    np.testing.assert_allclose(batch["x_endo"][0, 0].numpy(), endo_ref, rtol=1e-6, atol=1e-6)
    assert float(batch["revin_mu"][0, 0].item()) == pytest.approx(mu_ref, rel=1e-6, abs=1e-6)
    assert float(batch["revin_sigma"][0, 0].item()) == pytest.approx(sigma_ref, rel=1e-6, abs=1e-6)
    if vol_mode != "gjr_ewma":
        expected_cum = sigma_ref * np.sqrt(np.arange(1, horizon + 1, dtype=np.float32))
        np.testing.assert_allclose(
            batch["gjr_cum_sigma"][0, 0].numpy(), expected_cum, rtol=1e-5, atol=1e-6
        )


def test_panel_dataset_validation_and_lookback_one_edge_case() -> None:
    t_len, n_tickers, d_endo, c_exo = 20, 2, 3, 4
    calendar = pd.bdate_range("2022-01-03", periods=t_len)
    rng = np.random.default_rng(5)
    endo = rng.normal(0.0, 0.01, size=(t_len, n_tickers, d_endo)).astype(np.float32)
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close = np.full((t_len, n_tickers), 100.0, dtype=np.float64)
    tradable = np.ones((t_len, n_tickers), dtype=bool)

    with pytest.raises(ValueError, match="sigma_train_per_ticker"):
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=["A", "B"],
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[5],
            lookback=5,
            horizon=5,
            sigma_train_per_ticker=[0.01],
        )
    with pytest.raises(ValueError, match="sigma_train_per_ticker"):
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=["A", "B"],
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[5],
            lookback=5,
            horizon=5,
            sigma_train_per_ticker=[0.01, 0.0],
        )

    ds_l1 = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=["A", "B"],
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=[1],
        lookback=1,
        horizon=5,
        revin_vol_mode="ewma",
    )
    item = ds_l1[0]
    assert item["gjr_cum_sigma"].shape == (2, 5)
    assert item["regime_stats"].shape == (2, 4)
    assert torch.isfinite(item["gjr_cum_sigma"]).all()
    assert torch.isfinite(item["regime_stats"]).all()
