"""Smoke tests for Sprint 4.8 Wave 1: Frozen GJR(1,1)-Skew-t HTQF anchor and causal HAR."""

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
    HAR_FEATURE_DIM,
    HAR_WINDOWS,
    HTQF_DEFAULT_A,
    FrozenGJRAnchorPanel,
    compute_har_range_vol_panel,
    fit_htqf_params_to_quantiles,
    htqf_basis_numpy,
    precompute_frozen_gjr_anchor_panel,
)

pytestmark = pytest.mark.smoke

_STAGE1_TAUS: tuple[float, ...] = (
    0.005,
    0.01,
    0.015,
    0.025,
    0.035,
    0.05,
    0.075,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
)


def _simulate_gjr_skewt_panel(
    t_len: int,
    n_tickers: int,
    *,
    seed: int = 2026,
    alpha: float = 0.06,
    gamma: float = 0.10,
    beta: float = 0.80,
    uncond_sigma: float = 0.016,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic GJR(1,1) returns and [T, N, 3] endo panel (log_ret, parkinson, gk)."""
    rng = np.random.default_rng(seed)
    phi = alpha + 0.5 * gamma + beta
    var_bar = uncond_sigma**2
    omega = (1.0 - phi) * var_bar

    rets = np.empty((t_len, n_tickers), dtype=np.float64)
    endo = np.empty((t_len, n_tickers, 3), dtype=np.float32)
    for k in range(n_tickers):
        v = var_bar * (0.9 + 0.25 * k)
        for t in range(t_len):
            # Mildly fat-tailed standardized shock
            z_t = float(rng.standard_t(df=7.0) / np.sqrt(7.0 / 5.0))
            r_t = 0.0002 + np.sqrt(v) * z_t
            rets[t, k] = r_t
            sigma_t = np.sqrt(v)
            park = float(abs(r_t) * 0.6 + sigma_t * 0.5)
            gk = float(abs(r_t) * 0.5 + sigma_t * 0.45)
            endo[t, k, 0] = np.float32(r_t)
            endo[t, k, 1] = np.float32(park)
            endo[t, k, 2] = np.float32(gk)
            neg = 1.0 if r_t < 0.0 else 0.0
            v = omega + (alpha + gamma * neg) * (r_t * r_t) + beta * v
    return rets, endo


def test_htqf_basis_normalization_and_skewt_fit() -> None:
    taus = np.asarray(_STAGE1_TAUS, dtype=np.float64)
    z_norm = stats.norm.ppf(taus)

    basis_zero = htqf_basis_numpy(taus, 0.0, 0.0, a=HTQF_DEFAULT_A)
    np.testing.assert_allclose(basis_zero, z_norm, rtol=1e-12, atol=1e-12)

    basis_tails = htqf_basis_numpy(taus, u=1.2, v=1.6, a=HTQF_DEFAULT_A)
    assert basis_tails[-1] > z_norm[-1]
    assert basis_tails[0] < z_norm[0]

    dist = SkewStudent()
    for eta, lam in ((6.0, -0.30), (12.0, 0.20), (30.0, 0.0)):
        z_target = np.asarray(dist.ppf(list(taus), [eta, lam]), dtype=np.float64)
        m_hat, s_hat, u_hat, v_hat = fit_htqf_params_to_quantiles(z_target, taus)
        assert -1.5 <= m_hat <= 1.5
        assert 0.15 <= s_hat <= 2.0
        assert 0.0 <= u_hat <= 2.5
        assert 0.0 <= v_hat <= 2.5
        recon = m_hat + s_hat * htqf_basis_numpy(taus, u_hat, v_hat)
        rmse = float(np.sqrt(np.mean((recon - z_target) ** 2)))
        assert rmse < 0.05

    # Non-finite target triggers clean Gaussian fallback
    bad_target = z_norm.copy()
    bad_target[0] = np.nan
    assert fit_htqf_params_to_quantiles(bad_target, taus) == (0.0, 1.0, 0.0, 0.0)


def test_frozen_gjr_anchor_matches_arch_prefix_forecast() -> None:
    t_len, n_tickers, horizon = 240, 2, 10
    train_end = 160
    _rets, endo = _simulate_gjr_skewt_panel(t_len, n_tickers, seed=42)
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:train_end] = True

    anchor = precompute_frozen_gjr_anchor_panel(
        endo,
        tradable,
        train_mask,
        horizon=horizon,
        quantiles=_STAGE1_TAUS,
        min_history=60,
    )
    assert isinstance(anchor, FrozenGJRAnchorPanel)
    assert anchor.anchor_mu.shape == (t_len, n_tickers, horizon)
    assert anchor.anchor_sigma.shape == (t_len, n_tickers, horizon)
    assert anchor.anchor_gjr_sigma.shape == (t_len, n_tickers, horizon)
    assert anchor.anchor_u_init.shape == (n_tickers,)
    assert anchor.anchor_v_init.shape == (n_tickers,)
    assert anchor.sigma_train_per_ticker.shape == (n_tickers,)

    taus = np.asarray(_STAGE1_TAUS, dtype=np.float64)
    for k in range(n_tickers):
        r_train = endo[:train_end, k, 0].astype(np.float64)
        am = arch_model(
            r_train * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_tr = am.fit(disp="off", show_warning=False)

        z_q = np.asarray(
            am.distribution.ppf(
                list(_STAGE1_TAUS),
                [float(res_tr.params["eta"]), float(res_tr.params["lambda"])],
            ),
            dtype=np.float64,
        )

        for end_idx in (train_end, 200, 230):
            t_origin = end_idx - 1
            r_prefix = endo[:end_idx, k, 0].astype(np.float64)
            am_prefix = arch_model(
                r_prefix * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt"
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res_prefix = am_prefix.fix(res_tr.params)
                fc = res_prefix.forecast(horizon=horizon, reindex=False)

            mean_proj = fc.mean.values[-1].astype(np.float64) / 100.0
            var_proj = np.maximum(fc.variance.values[-1].astype(np.float64) / 10000.0, 1e-12)
            mu_cum_ref = np.cumsum(mean_proj)
            sigma_cum_ref = np.sqrt(np.cumsum(var_proj))

            np.testing.assert_allclose(
                anchor.anchor_gjr_sigma[t_origin, k],
                sigma_cum_ref,
                rtol=2e-2,
                atol=5e-4,
            )

            # Reconstructed HTQF quantile grid matches Skew-t GJR-GARCH quantile grid closely
            q_ref = mu_cum_ref[:, None] + sigma_cum_ref[:, None] * z_q[None, :]
            basis_k = htqf_basis_numpy(
                taus,
                float(anchor.anchor_u_init[k]),
                float(anchor.anchor_v_init[k]),
            )
            q_htqf = (
                anchor.anchor_mu[t_origin, k, :, None]
                + anchor.anchor_sigma[t_origin, k, :, None] * basis_k[None, :]
            )
            np.testing.assert_allclose(q_htqf, q_ref, rtol=3e-2, atol=3e-3)


def test_har_exact_rolling_means_and_zero_future_leakage() -> None:
    t_len, n_tickers, horizon, lookback = 200, 3, 10, 48
    train_end = 120
    rets, endo = _simulate_gjr_skewt_panel(t_len, n_tickers, seed=99)
    exo = np.random.default_rng(100).normal(0.0, 1.0, size=(t_len, n_tickers, 6)).astype(
        np.float32
    )
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2020-01-02", periods=t_len)
    tickers = [f"A{k}" for k in range(n_tickers)]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:train_end] = True

    anchor_clean = precompute_frozen_gjr_anchor_panel(
        endo, tradable, train_mask, horizon=horizon, min_history=60
    )
    har_clean = compute_har_range_vol_panel(
        endo, tradable, anchor_clean.sigma_train_per_ticker
    )
    assert HAR_WINDOWS == (1, 2, 5, 22)
    assert HAR_FEATURE_DIM == 16
    assert har_clean.shape == (t_len, n_tickers, HAR_FEATURE_DIM)
    assert har_clean.dtype == np.float32
    assert np.isfinite(har_clean).all()
    assert (har_clean >= 0.0).all() and (har_clean <= 10.0).all()

    # Exact manual verification at t=0, t=3, t=30 for ticker 0
    sigma0 = float(anchor_clean.sigma_train_per_ticker[0])
    ch = np.stack(
        [
            endo[:, 0, 2].astype(np.float64),
            endo[:, 0, 1].astype(np.float64),
            np.abs(endo[:, 0, 0].astype(np.float64)),
            np.maximum(-endo[:, 0, 0].astype(np.float64), 0.0),
        ],
        axis=-1,
    )
    for t_chk in (0, 3, 30):
        expected_parts = []
        for w in HAR_WINDOWS:
            lo = max(0, t_chk - w + 1)
            expected_parts.append(np.clip(ch[lo : t_chk + 1].mean(axis=0) / sigma0, 0.0, 10.0))
        np.testing.assert_allclose(
            har_clean[t_chk, 0],
            np.concatenate(expected_parts, axis=0).astype(np.float32),
            rtol=1e-6,
            atol=1e-6,
        )

    # Mutate all future bars strictly > t_cut (and >= train_end)
    t_cut = 150
    endo_pert = endo.copy()
    endo_pert[t_cut + 1 :, :, :] = 500.0
    tradable_pert = tradable.copy()
    tradable_pert[t_cut + 1 :, 0] = False

    anchor_pert = precompute_frozen_gjr_anchor_panel(
        endo_pert, tradable_pert, train_mask, horizon=horizon, min_history=60
    )
    har_pert = compute_har_range_vol_panel(
        endo_pert, tradable_pert, anchor_pert.sigma_train_per_ticker
    )

    np.testing.assert_array_equal(anchor_clean.anchor_u_init, anchor_pert.anchor_u_init)
    np.testing.assert_array_equal(anchor_clean.anchor_v_init, anchor_pert.anchor_v_init)
    np.testing.assert_array_equal(
        anchor_clean.sigma_train_per_ticker, anchor_pert.sigma_train_per_ticker
    )
    np.testing.assert_array_equal(
        anchor_clean.anchor_mu[: t_cut + 1], anchor_pert.anchor_mu[: t_cut + 1]
    )
    np.testing.assert_array_equal(
        anchor_clean.anchor_sigma[: t_cut + 1], anchor_pert.anchor_sigma[: t_cut + 1]
    )
    np.testing.assert_array_equal(
        anchor_clean.anchor_gjr_sigma[: t_cut + 1],
        anchor_pert.anchor_gjr_sigma[: t_cut + 1],
    )
    np.testing.assert_array_equal(har_clean[: t_cut + 1], har_pert[: t_cut + 1])

    # Dataset level anti-leakage for sample end_idx <= t_cut + 1 (so t_origin <= t_cut)
    sample_indices = np.array([lookback, 100, t_cut + 1], dtype=np.int64)
    ds_clean = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=sample_indices,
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
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable_pert,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode="gjr_garch_frozen",
        anchor_panel=anchor_pert,
        har_features_panel=har_pert,
    )
    for idx in range(len(sample_indices)):
        it_c = ds_clean[idx]
        it_p = ds_pert[idx]
        for key in (
            "x_endo",
            "revin_sigma",
            "gjr_cum_sigma",
            "regime_stats",
            "har_features",
            "anchor_mu",
            "anchor_sigma",
            "anchor_gjr_sigma",
            "anchor_u_init",
            "anchor_v_init",
        ):
            assert torch.equal(it_c[key], it_p[key]), f"Leakage in {key} at idx={idx}"


def test_short_flat_and_non_tradable_fallbacks() -> None:
    t_len, n_tickers, horizon = 80, 4, 10
    _, endo = _simulate_gjr_skewt_panel(t_len, n_tickers, seed=7)
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:50] = True

    # Ticker 0: short history (< min_history=60)
    # Ticker 1: flat returns & zero vol
    endo[:, 1, :] = 0.0
    # Ticker 2: completely non-tradable
    tradable[:, 2] = False
    # Ticker 3: sparse NaNs and non-tradable bars
    endo[10:15, 3, :] = np.nan
    tradable[20:25, 3] = False

    anchor = precompute_frozen_gjr_anchor_panel(
        endo, tradable, train_mask, horizon=horizon, min_history=60
    )
    har = compute_har_range_vol_panel(endo, tradable, anchor.sigma_train_per_ticker)

    for arr in (
        anchor.anchor_mu,
        anchor.anchor_sigma,
        anchor.anchor_gjr_sigma,
        anchor.anchor_u_init,
        anchor.anchor_v_init,
        anchor.sigma_train_per_ticker,
        har,
    ):
        assert np.isfinite(arr).all()

    assert (anchor.anchor_sigma > 0.0).all()
    assert (anchor.anchor_gjr_sigma > 0.0).all()
    assert (anchor.sigma_train_per_ticker > 0.0).all()
    assert (har >= 0.0).all() and (har <= 10.0).all()
    # Non-tradable ticker 2 has zero HAR features everywhere
    np.testing.assert_array_equal(har[:, 2, :], np.zeros((t_len, HAR_FEATURE_DIM), dtype=np.float32))
    # Ticker 3 at w=1 (first 4 features) is zero on non-tradable/NaN bars
    np.testing.assert_array_equal(har[10:15, 3, :4], np.zeros((5, 4), dtype=np.float32))
    np.testing.assert_array_equal(har[20:25, 3, :4], np.zeros((5, 4), dtype=np.float32))


@pytest.mark.parametrize("vol_mode", ["window_std", "ewma", "gjr_ewma", "gjr_garch_frozen"])
@pytest.mark.parametrize("with_anchor", [False, True])
def test_panel_dataset_backward_compat_and_dataloader_collation(
    vol_mode: str,
    with_anchor: bool,
) -> None:
    t_len, n_tickers, d_endo, c_exo = 120, 3, 3, 5
    lookback, horizon = 32, 10
    rets, endo = _simulate_gjr_skewt_panel(t_len, n_tickers, seed=55)
    rng = np.random.default_rng(56)
    exo = rng.normal(0.0, 1.0, size=(t_len, n_tickers, c_exo)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    tradable = np.ones((t_len, n_tickers), dtype=bool)
    calendar = pd.bdate_range("2021-01-04", periods=t_len)
    tickers = [f"T{k}" for k in range(n_tickers)]

    anchor: FrozenGJRAnchorPanel | None = None
    if with_anchor:
        train_mask = np.zeros(t_len, dtype=bool)
        train_mask[:80] = True
        anchor = precompute_frozen_gjr_anchor_panel(
            endo, tradable, train_mask, horizon=horizon, min_history=60
        )

    bag_embs = rng.normal(0.0, 0.1, size=(t_len, n_tickers, 2, 768)).astype(np.float32)
    bag_mask = np.ones((t_len, n_tickers, 2), dtype=bool)
    msg_count = np.full((t_len, n_tickers), 2, dtype=np.int64)

    ds = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=tradable,
        sample_indices=[32, 48, 64, 80],
        lookback=lookback,
        horizon=horizon,
        revin_vol_mode=vol_mode,  # type: ignore[arg-type]
        anchor_panel=anchor,
        har_features_panel=None,
        bag_embs_panel=bag_embs,
        bag_mask_panel=bag_mask,
        msg_count_panel=msg_count,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    expected_shapes = {
        "x_endo": (2, n_tickers, lookback, d_endo),
        "x_exo": (2, n_tickers, lookback, c_exo),
        "y": (2, n_tickers, horizon),
        "revin_mu": (2, n_tickers),
        "revin_sigma": (2, n_tickers),
        "gjr_cum_sigma": (2, n_tickers, horizon),
        "regime_stats": (2, n_tickers, 4),
        "har_features": (2, n_tickers, HAR_FEATURE_DIM),
        "anchor_mu": (2, n_tickers, horizon),
        "anchor_sigma": (2, n_tickers, horizon),
        "anchor_gjr_sigma": (2, n_tickers, horizon),
        "anchor_u_init": (2, n_tickers),
        "anchor_v_init": (2, n_tickers),
        "is_tradable": (2, n_tickers),
        "date_idx": (2,),
        "bag_embs": (2, n_tickers, lookback, 2, 768),
        "bag_mask": (2, n_tickers, lookback, 2),
        "msg_count": (2, n_tickers, lookback),
    }
    for key, shape in expected_shapes.items():
        assert key in batch, f"Missing expected key {key!r}"
        assert tuple(batch[key].shape) == shape
        if batch[key].is_floating_point():
            assert torch.isfinite(batch[key]).all(), f"Non-finite values in batch[{key!r}]"

    assert torch.all(batch["anchor_sigma"] > 0.0)
    assert torch.all(batch["anchor_gjr_sigma"] > 0.0)
    if not with_anchor:
        assert torch.all(batch["anchor_u_init"] == 0.0)
        assert torch.all(batch["anchor_v_init"] == 0.0)
