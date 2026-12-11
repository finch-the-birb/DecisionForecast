"""Smoke tests for Sprint 4.9 Wave 1: Exact Skew-t GJR anchor, filter sync, and lookback=60."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from arch import arch_model
from arch.univariate import SkewStudent
from scipy import stats
from torch.utils.data import DataLoader

from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import (
    _DEFAULT_STAGE1_QUANTILES,
    HAR_FEATURE_DIM,
    HTQF_DEFAULT_A,
    FrozenGJRAnchorPanel,
    compute_har_range_vol_panel,
    fit_htqf_params_to_quantiles,
    htqf_basis_numpy,
    precompute_frozen_gjr_anchor_panel,
)
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.training.econometric_runner import (
    _fit_frozen_gjr_garch,
    _predict_frozen_gjr_garch_with_fitted,
)

pytestmark = pytest.mark.smoke


def _simulate_heavy_asymmetric_gjr_panel(
    t_len: int,
    n_tickers: int,
    *,
    seed: int = 4901,
    eta: float = 4.6,
    lam: float = -0.35,
    mu: float = 0.0003,
    alpha: float = 0.06,
    gamma: float = 0.11,
    beta: float = 0.85,
    uncond_sigma: float = 0.017,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate GJR(1,1) returns with genuine heavy-tailed asymmetric Hansen Skew-t shocks."""
    dist = SkewStudent(seed=seed)
    sim_fn = dist.simulate([eta, lam])
    rng = np.random.default_rng(seed + 17)

    phi = alpha + 0.5 * gamma + beta
    var_bar = uncond_sigma**2
    omega = (1.0 - phi) * var_bar

    rets = np.empty((t_len, n_tickers), dtype=np.float64)
    endo = np.empty((t_len, n_tickers, 3), dtype=np.float32)
    for k in range(n_tickers):
        z_seq = np.asarray(sim_fn(t_len), dtype=np.float64)
        v = var_bar * (0.85 + 0.25 * k)
        mu_k = mu * (1.0 - 0.6 * k)
        for t in range(t_len):
            sigma_t = float(np.sqrt(v))
            eps_t = sigma_t * float(z_seq[t])
            r_t = mu_k + eps_t
            rets[t, k] = r_t
            park = abs(r_t) * 0.62 + sigma_t * float(rng.uniform(0.42, 0.58))
            gk = abs(r_t) * 0.51 + sigma_t * float(rng.uniform(0.38, 0.52))
            endo[t, k, 0] = np.float32(r_t)
            endo[t, k, 1] = np.float32(park)
            endo[t, k, 2] = np.float32(gk)
            neg = 1.0 if eps_t < 0.0 else 0.0
            v = omega + (alpha + gamma * neg) * (eps_t * eps_t) + beta * v
    return rets, endo


def test_exact_skewt_quantile_preservation_and_econometric_runner_parity() -> None:
    """Verify 0.0 L2 error on anchor_z_q vs Skew-t ppf and <1e-5 parity with gjr_garch_frozen."""
    t_len, n_tickers, horizon = 320, 4, 10
    train_end = 220
    taus = _DEFAULT_STAGE1_QUANTILES
    taus_arr = np.asarray(taus, dtype=np.float64)

    rets, endo = _simulate_heavy_asymmetric_gjr_panel(t_len, n_tickers, seed=4901)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    tradable[:20, 2] = False  # delayed listing inside train window
    tradable[245:250, 3] = False  # OOS trading halt

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:train_end] = True

    anchor = precompute_frozen_gjr_anchor_panel(
        endo,
        tradable,
        train_mask,
        horizon=horizon,
        quantiles=taus,
        min_history=60,
    )
    assert anchor.anchor_gjr_mu is not None
    assert anchor.anchor_z_q is not None
    assert anchor.anchor_gjr_mu.shape == (t_len, n_tickers, horizon)
    assert anchor.anchor_gjr_mu.dtype == np.float32
    assert anchor.anchor_z_q.shape == (n_tickers, len(taus))
    assert anchor.anchor_z_q.dtype == np.float32

    # Show HTQF basis incurs strictly non-zero L2 distortion on heavy asymmetric Skew-t
    heavy_dist = SkewStudent()
    z_heavy = np.asarray(heavy_dist.ppf(list(taus), [4.5, -0.35]), dtype=np.float64)
    m_h, s_h, u_h, v_h = fit_htqf_params_to_quantiles(z_heavy, taus_arr, a=HTQF_DEFAULT_A)
    z_htqf_recon = (m_h + s_h * htqf_basis_numpy(taus_arr, u_h, v_h, a=HTQF_DEFAULT_A)).astype(
        np.float32
    )
    htqf_l2_err = float(np.linalg.norm(z_htqf_recon - z_heavy.astype(np.float32)))
    assert htqf_l2_err > 1e-2

    # Compare against arch Skew-t ppf and econometric_runner._predict_frozen_gjr_garch_with_fitted
    states = _fit_frozen_gjr_garch(
        endo_panel=endo,
        is_tradable_panel=tradable,
        train_end=train_end,
        horizon=horizon,
        quantiles=taus,
        min_history=60,
    )
    eval_indices = np.arange(train_end, t_len - horizon + 1, 5, dtype=np.int64)
    preds_econ, _, _ = _predict_frozen_gjr_garch_with_fitted(
        states,
        endo_panel=endo,
        close_panel=close,
        is_tradable_panel=tradable,
        eval_indices=eval_indices,
        horizon=horizon,
        n_quantiles=len(taus),
    )

    for k in range(n_tickers):
        r_train = endo[:train_end, k, 0].astype(np.float64)[tradable[:train_end, k]]
        am = arch_model(
            r_train * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_tr = am.fit(disp="off", show_warning=False)

        z_ppf_f32 = np.sort(
            np.asarray(
                am.distribution.ppf(
                    list(taus),
                    [float(res_tr.params["eta"]), float(res_tr.params["lambda"])],
                ),
                dtype=np.float64,
            )
        ).astype(np.float32)

        # Exact 0.000000 L2 approximation error in float32 against Skew-t ppf
        l2_err_exact = float(np.linalg.norm(anchor.anchor_z_q[k] - z_ppf_f32))
        assert l2_err_exact == 0.0
        assert np.all(np.diff(anchor.anchor_z_q[k]) > 0.0)

        # Exact mu_cum without m_k * sigma_cum shift
        expected_mu_cum = (
            np.arange(1, horizon + 1, dtype=np.float64) * (float(res_tr.params["mu"]) / 100.0)
        ).astype(np.float32)
        np.testing.assert_array_equal(anchor.anchor_gjr_mu[0, k], expected_mu_cum)
        np.testing.assert_array_equal(anchor.anchor_gjr_mu[-1, k], expected_mu_cum)

        # Exact forecast parity with gjr_garch_frozen (< 1e-5 across all OOS eval_indices)
        q_exact = (
            anchor.anchor_gjr_mu[eval_indices - 1, k, :, None]
            + anchor.anchor_gjr_sigma[eval_indices - 1, k, :, None] * anchor.anchor_z_q[k, None, :]
        )
        max_abs_diff = float(np.max(np.abs(q_exact.astype(np.float64) - preds_econ[:, k, :, :])))
        assert max_abs_diff < 1e-5, f"Ticker {k} max_abs_diff={max_abs_diff:.3e} >= 1e-5"


def test_strict_causal_zero_leakage_gjr_garch_frozen() -> None:
    """Corrupting t > t_origin with +-50.0 shocks leaves end_idx = t_origin + 1 bit-identical."""
    t_len, n_tickers, horizon, lookback = 240, 3, 10, 60
    train_end = 150
    rets, endo = _simulate_heavy_asymmetric_gjr_panel(t_len, n_tickers, seed=4902)
    rng = np.random.default_rng(4903)
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, 8)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2020-01-02", periods=t_len)
    tickers = [f"SYM{k}" for k in range(n_tickers)]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:train_end] = True

    anchor_clean = precompute_frozen_gjr_anchor_panel(
        endo, tradable, train_mask, horizon=horizon, min_history=60
    )
    har_clean = compute_har_range_vol_panel(
        endo, tradable, anchor_clean.sigma_train_per_ticker
    )

    for t_origin in (train_end - 1, train_end + 35):
        end_idx = t_origin + 1
        endo_pert = endo.copy()
        exo_pert = exo.copy()
        close_pert = close.copy()
        tradable_pert = tradable.copy()

        # Inject alternating +50.0 / -50.0 shocks strictly after t_origin
        n_fut = t_len - (t_origin + 1)
        alt_signs = np.where(np.arange(n_fut)[:, None, None] % 2 == 0, 50.0, -50.0).astype(
            np.float32
        )
        endo_pert[t_origin + 1 :] = alt_signs
        exo_pert[t_origin + 1 :] = -alt_signs[:, :, :1]
        close_pert[t_origin + 1 :] = 1e6
        tradable_pert[t_origin + 1 :, 0] = False

        anchor_pert = precompute_frozen_gjr_anchor_panel(
            endo_pert, tradable_pert, train_mask, horizon=horizon, min_history=60
        )
        har_pert = compute_har_range_vol_panel(
            endo_pert, tradable_pert, anchor_pert.sigma_train_per_ticker
        )

        assert anchor_clean.anchor_gjr_mu is not None and anchor_pert.anchor_gjr_mu is not None
        assert anchor_clean.anchor_z_q is not None and anchor_pert.anchor_z_q is not None
        np.testing.assert_array_equal(
            anchor_clean.anchor_gjr_mu[: t_origin + 1],
            anchor_pert.anchor_gjr_mu[: t_origin + 1],
        )
        np.testing.assert_array_equal(
            anchor_clean.anchor_gjr_sigma[: t_origin + 1],
            anchor_pert.anchor_gjr_sigma[: t_origin + 1],
        )
        np.testing.assert_array_equal(anchor_clean.anchor_z_q, anchor_pert.anchor_z_q)
        np.testing.assert_array_equal(har_clean[: t_origin + 1], har_pert[: t_origin + 1])

        ds_clean = SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[end_idx],
            lookback=lookback,
            horizon=horizon,
            revin_vol_mode="gjr_garch_frozen",
            anchor_panel=anchor_clean,
            har_features_panel=har_clean,
        )
        ds_pert = SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo_pert,
            exo_panel=exo_pert,
            close_panel=close_pert,
            is_tradable_panel=tradable_pert,
            sample_indices=[end_idx],
            lookback=lookback,
            horizon=horizon,
            revin_vol_mode="gjr_garch_frozen",
            anchor_panel=anchor_pert,
            har_features_panel=har_pert,
        )

        item_clean = ds_clean[0]
        item_pert = ds_pert[0]
        checked_keys = (
            "x_endo",
            "x_exo",
            "revin_mu",
            "revin_sigma",
            "gjr_cum_sigma",
            "regime_stats",
            "anchor_gjr_mu",
            "anchor_gjr_sigma",
            "anchor_z_q",
            "anchor_mu",
            "anchor_sigma",
            "anchor_u_init",
            "anchor_v_init",
            "har_features",
            "is_tradable",
            "date_idx",
        )
        for key in checked_keys:
            assert torch.equal(item_clean[key], item_pert[key]), (
                f"Causal leakage in {key!r} at end_idx={end_idx} (t_origin={t_origin})"
            )


def test_weekly_aligned_lookback_60_split_invariance_and_panel_collation() -> None:
    """Verify bit-identical val1/val2/test splits for lookback=60 vs 96 and [B,N,60,3]/[B,N,60,19]."""
    calendar_full = pd.bdate_range("2015-01-02", "2023-12-29")
    splits_60 = stage1_walk_forward_splits(
        calendar_full, horizon=10, embargo=14, lookback=60, folds=DEFAULT_FOLDS
    )
    splits_96 = stage1_walk_forward_splits(
        calendar_full, horizon=10, embargo=14, lookback=96, folds=DEFAULT_FOLDS
    )
    assert len(splits_60) == len(DEFAULT_FOLDS) == 3
    assert len(splits_96) == len(DEFAULT_FOLDS) == 3

    for fw_60, fw_96 in zip(splits_60, splits_96, strict=True):
        assert fw_60.fold == fw_96.fold
        np.testing.assert_array_equal(fw_60.val1_end_idx, fw_96.val1_end_idx)
        np.testing.assert_array_equal(fw_60.val2_end_idx, fw_96.val2_end_idx)
        np.testing.assert_array_equal(fw_60.test_end_idx, fw_96.test_end_idx)
        assert int(fw_60.train_end_idx[0]) == 60
        assert int(fw_96.train_end_idx[0]) == 96
        assert int(fw_60.train_end_idx[-1]) == int(fw_96.train_end_idx[-1])

    # Slice the exact same panel arrays with lookback=60 vs lookback=96 without rebuilding caches
    t_len, n_tickers, d_endo, c_exo, horizon = 220, 3, 3, 19, 10
    rng = np.random.default_rng(4904)
    rets, endo = _simulate_heavy_asymmetric_gjr_panel(t_len, n_tickers, seed=4905)
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    cal_sub = pd.bdate_range("2021-01-04", periods=t_len)
    tickers = [f"EQ{k}" for k in range(n_tickers)]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:140] = True
    anchor = precompute_frozen_gjr_anchor_panel(
        endo, tradable, train_mask, horizon=horizon, min_history=60
    )
    har = compute_har_range_vol_panel(endo, tradable, anchor.sigma_train_per_ticker)

    eval_idx = [150, 160, 170, 180]
    ds_60 = SynchronizedPanelDataset(
        calendar=cal_sub,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=eval_idx,
        lookback=60,
        horizon=horizon,
        revin_vol_mode="gjr_garch_frozen",
        anchor_panel=anchor,
        har_features_panel=har,
    )
    ds_96 = SynchronizedPanelDataset(
        calendar=cal_sub,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=eval_idx,
        lookback=96,
        horizon=horizon,
        revin_vol_mode="gjr_garch_frozen",
        anchor_panel=anchor,
        har_features_panel=har,
    )

    batch_60 = next(iter(DataLoader(ds_60, batch_size=4, shuffle=False, num_workers=0)))
    batch_96 = next(iter(DataLoader(ds_96, batch_size=4, shuffle=False, num_workers=0)))

    assert tuple(batch_60["x_endo"].shape) == (4, n_tickers, 60, d_endo)
    assert tuple(batch_60["x_exo"].shape) == (4, n_tickers, 60, c_exo)
    assert tuple(batch_60["anchor_gjr_mu"].shape) == (4, n_tickers, horizon)
    assert tuple(batch_60["anchor_gjr_sigma"].shape) == (4, n_tickers, horizon)
    assert tuple(batch_60["anchor_z_q"].shape) == (4, n_tickers, len(_DEFAULT_STAGE1_QUANTILES))
    assert tuple(batch_60["har_features"].shape) == (4, n_tickers, HAR_FEATURE_DIM)

    # Targets, frozen GJR anchor states, RevIN sigma, and HAR features at t_origin are invariant to L!
    for invariant_key in (
        "y",
        "revin_sigma",
        "gjr_cum_sigma",
        "regime_stats",
        "har_features",
        "anchor_gjr_mu",
        "anchor_gjr_sigma",
        "anchor_z_q",
        "date_idx",
    ):
        assert torch.equal(batch_60[invariant_key], batch_96[invariant_key]), (
            f"Expected {invariant_key!r} to be lookback-invariant under gjr_garch_frozen"
        )
    # Trailing 60 exo rows match the tail of lookback=96 exo window
    assert torch.equal(batch_60["x_exo"], batch_96["x_exo"][:, :, -60:, :])


def test_anchor_panel_optional_fields_backward_compatibility_and_fallbacks() -> None:
    """Verify legacy 6-field FrozenGJRAnchorPanel, None fallbacks, and shape validation."""
    t_len, n_tickers, horizon, lookback = 90, 3, 10, 30
    rets, endo = _simulate_heavy_asymmetric_gjr_panel(t_len, n_tickers, seed=4906)
    # Force ticker 2 to fall back in precompute_frozen_gjr_anchor_panel (flat zero returns)
    endo[:, 2, :] = 0.0
    exo = np.zeros((t_len, n_tickers, 4), dtype=np.float32)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2022-01-03", periods=t_len)
    tickers = ["T0", "T1", "T2"]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:65] = True
    full_anchor = precompute_frozen_gjr_anchor_panel(
        endo, tradable, train_mask, horizon=horizon, min_history=60
    )
    assert full_anchor.anchor_z_q is not None
    assert full_anchor.anchor_gjr_mu is not None
    z_norm_ref = stats.norm.ppf(_DEFAULT_STAGE1_QUANTILES).astype(np.float32)
    np.testing.assert_array_equal(full_anchor.anchor_z_q[2], z_norm_ref)
    np.testing.assert_array_equal(
        full_anchor.anchor_gjr_mu[:, 2, :], np.zeros((t_len, horizon), dtype=np.float32)
    )

    # Construct legacy 6-field FrozenGJRAnchorPanel (both keyword and positional)
    legacy_kw = FrozenGJRAnchorPanel(
        anchor_mu=full_anchor.anchor_mu,
        anchor_sigma=full_anchor.anchor_sigma,
        anchor_gjr_sigma=full_anchor.anchor_gjr_sigma,
        anchor_u_init=full_anchor.anchor_u_init,
        anchor_v_init=full_anchor.anchor_v_init,
        sigma_train_per_ticker=full_anchor.sigma_train_per_ticker,
    )
    legacy_pos = FrozenGJRAnchorPanel(
        full_anchor.anchor_mu,
        full_anchor.anchor_sigma,
        full_anchor.anchor_gjr_sigma,
        full_anchor.anchor_u_init,
        full_anchor.anchor_v_init,
        full_anchor.sigma_train_per_ticker,
    )
    assert legacy_kw.anchor_gjr_mu is None
    assert legacy_kw.anchor_z_q is None
    assert legacy_pos.anchor_gjr_mu is None
    assert legacy_pos.anchor_z_q is None

    custom_q = (0.05, 0.50, 0.95)
    ds_legacy = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=[35, 50],
        lookback=lookback,
        horizon=horizon,
        quantiles=custom_q,
        revin_vol_mode="gjr_garch_frozen",
        anchor_panel=legacy_kw,
    )
    batch_legacy = next(iter(DataLoader(ds_legacy, batch_size=2, shuffle=False)))
    assert torch.equal(batch_legacy["anchor_gjr_mu"], batch_legacy["anchor_mu"])
    expected_z = torch.from_numpy(
        np.broadcast_to(
            stats.norm.ppf(custom_q).astype(np.float32)[None, None, :],
            (2, n_tickers, len(custom_q)),
        ).copy()
    )
    assert torch.equal(batch_legacy["anchor_z_q"], expected_z)
    assert batch_legacy["anchor_gjr_mu"].dtype == torch.float32
    assert batch_legacy["anchor_z_q"].dtype == torch.float32

    # Validation checks for non-increasing quantiles and mismatched optional field shapes
    with pytest.raises(ValueError, match="strictly increasing"):
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[35],
            lookback=lookback,
            horizon=horizon,
            quantiles=(0.50, 0.10, 0.90),
        )

    with pytest.raises(ValueError, match="anchor_z_q"):
        SynchronizedPanelDataset(
            calendar=calendar,
            tickers=tickers,
            endo_panel=endo,
            exo_panel=exo,
            close_panel=close,
            is_tradable_panel=tradable,
            sample_indices=[35],
            lookback=lookback,
            horizon=horizon,
            quantiles=custom_q,  # Q=3 vs full_anchor.anchor_z_q shape (3, 15)
            anchor_panel=full_anchor,
        )
