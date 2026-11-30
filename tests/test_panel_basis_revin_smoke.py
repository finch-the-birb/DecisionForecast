"""Synthetic causality, invariance, walk-forward, and 1-batch smoke tests for Sprint 1 Task 2."""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import src.features.orthogonal_basis as ob_mod
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.selective_norm import RobustExoScaler, selective_revin_stage1
from src.data.walk_forward import FourStageFoldWindows, stage1_walk_forward_splits
from src.features.orthogonal_basis import (
    ENDO_COLUMNS,
    EXO_MACRO_COLUMNS,
    EXO_TECH_COLUMNS,
    compute_macro_exogenous,
    compute_orthogonal_basis,
)

pytestmark = pytest.mark.smoke


def _make_synthetic_ohlcv(calendar: pd.DatetimeIndex, seed: int, base_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(calendar)
    rets = rng.normal(loc=0.0004, scale=0.015, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    spread = np.abs(rng.normal(0.008, 0.004, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    volume = rng.integers(100_000, 2_000_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=calendar,
    )


def _make_synthetic_vix(calendar: pd.DatetimeIndex, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    levels = 18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(calendar))))
    return pd.Series(np.clip(levels, 9.0, 80.0), index=calendar, name="vix")


def test_orthogonal_basis_and_macro_causality_and_no_treeshap_rfft() -> None:
    tree = ast.parse(inspect.getsource(ob_mod))
    imported_names = {
        alias.name.lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    attr_names = {
        node.attr.lower()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    }
    assert not any("shap" in name for name in imported_names)
    assert "rfft" not in attr_names and "fft" not in attr_names
    all_cols = " ".join((*ENDO_COLUMNS, *EXO_TECH_COLUMNS, *EXO_MACRO_COLUMNS)).lower()
    assert "fft" not in all_cols and "shap" not in all_cols

    calendar = pd.bdate_range("2022-01-03", periods=130)
    ohlcv = _make_synthetic_ohlcv(calendar, seed=11)
    spy = _make_synthetic_ohlcv(calendar, seed=22, base_price=400.0)
    vix = _make_synthetic_vix(calendar, seed=33)

    endo_df, exo_tech_df = compute_orthogonal_basis(ohlcv)
    exo_macro_df = compute_macro_exogenous(spy, vix, calendar)

    assert endo_df.shape == (130, 3)
    assert list(endo_df.columns) == list(ENDO_COLUMNS)
    assert exo_tech_df.shape == (130, 12)
    assert list(exo_tech_df.columns) == list(EXO_TECH_COLUMNS)
    assert exo_macro_df.shape == (130, 7)
    assert list(exo_macro_df.columns) == list(EXO_MACRO_COLUMNS)
    assert np.isfinite(endo_df.to_numpy()).all()
    assert np.isfinite(exo_tech_df.to_numpy()).all()
    assert np.isfinite(exo_macro_df.to_numpy()).all()

    # Strict causality: perturbing t' > t_cut causes zero change at <= t_cut
    t_cut = 80
    ohlcv_fut = ohlcv.copy()
    ohlcv_fut.iloc[t_cut + 1 :] *= 2.5
    spy_fut = spy.copy()
    spy_fut.iloc[t_cut + 1 :] *= 1.8
    vix_fut = vix.copy()
    vix_fut.iloc[t_cut + 1 :] *= 3.0

    endo_pert, tech_pert = compute_orthogonal_basis(ohlcv_fut)
    macro_pert = compute_macro_exogenous(spy_fut, vix_fut, calendar)

    np.testing.assert_array_equal(
        endo_df.iloc[: t_cut + 1].to_numpy(),
        endo_pert.iloc[: t_cut + 1].to_numpy(),
    )
    np.testing.assert_array_equal(
        exo_tech_df.iloc[: t_cut + 1].to_numpy(),
        tech_pert.iloc[: t_cut + 1].to_numpy(),
    )
    np.testing.assert_array_equal(
        exo_macro_df.iloc[: t_cut + 1].to_numpy(),
        macro_pert.iloc[: t_cut + 1].to_numpy(),
    )


def test_robust_exo_scaler_and_selective_revin_invariance() -> None:
    rng = np.random.default_rng(7)
    t_len, n_tickers = 80, 3
    names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    assert len(names) == 19

    panel = rng.normal(0.0, 1.0, size=(t_len, n_tickers, 19)).astype(np.float32)
    rsi_idx = names.index("rsi_14")
    pctb_idx = names.index("bb_pctb_20d")
    vix_idx = names.index("vix_log_level")
    panel[..., rsi_idx] = np.linspace(0.0, 100.0, t_len)[:, None]
    panel[..., pctb_idx] = np.linspace(0.0, 1.0, t_len)[:, None]
    panel[..., vix_idx] = np.log(np.linspace(12.0, 45.0, t_len))[:, None]

    train_mask = np.zeros(t_len, dtype=bool)
    train_mask[:50] = True

    scaler = RobustExoScaler().fit(panel, names, train_mask)
    scaled_a = scaler.transform(panel)

    # Perturbing non-train rows must not alter scaler fit stats or scaled train rows
    panel_val_pert = panel.copy()
    panel_val_pert[50:] += 50.0
    scaler_b = RobustExoScaler().fit(panel_val_pert, names, train_mask)
    scaled_b = scaler_b.transform(panel_val_pert)
    np.testing.assert_allclose(scaled_a[:50], scaled_b[:50], atol=1e-6)

    # Bounded oscillators scaled affinely to [-1, 1]
    np.testing.assert_allclose(scaled_a[0, :, rsi_idx], -1.0, atol=1e-6)
    np.testing.assert_allclose(scaled_a[-1, :, rsi_idx], 1.0, atol=1e-6)
    np.testing.assert_allclose(scaled_a[0, :, pctb_idx], -1.0, atol=1e-6)
    np.testing.assert_allclose(scaled_a[-1, :, pctb_idx], 1.0, atol=1e-6)

    # Selective RevIN: (mu, sigma) solely from returns; vol scaled without centering; x_exo untouched
    x_endo = np.column_stack(
        [
            rng.normal(0.001, 0.02, size=96),
            np.abs(rng.normal(0.015, 0.005, size=96)) + 0.002,
            np.abs(rng.normal(0.014, 0.005, size=96)) + 0.002,
        ]
    ).astype(np.float32)
    x_exo = scaled_a[:96, 0, :] if scaled_a.shape[0] >= 96 else rng.normal(size=(96, 19)).astype(np.float32)
    # Shift VIX channel strongly to verify regime level preservation
    x_exo[:, vix_idx] = 3.5

    endo_norm, exo_pass, mu, sigma = selective_revin_stage1(x_endo, x_exo)
    assert endo_norm.shape == (96, 3) and endo_norm.dtype == np.float32
    assert exo_pass.shape == (96, 19) and exo_pass.dtype == np.float32
    np.testing.assert_array_equal(exo_pass, x_exo)
    np.testing.assert_allclose(endo_norm[:, 0].mean(), 0.0, atol=1e-5)
    np.testing.assert_allclose(endo_norm[:, 0].std(ddof=0), 1.0, atol=1e-5)
    np.testing.assert_allclose(endo_norm[:, 1], x_endo[:, 1] / sigma, rtol=1e-5)
    np.testing.assert_allclose(endo_norm[:, 2], x_endo[:, 2] / sigma, rtol=1e-5)
    assert (endo_norm[:, 1:] >= 0.0).all()

    # Changing volatility channels does NOT alter (mu, sigma) or return channel
    x_endo_vol_pert = x_endo.copy()
    x_endo_vol_pert[:, 1:] *= 4.0
    endo_norm2, _, mu2, sigma2 = selective_revin_stage1(x_endo_vol_pert, x_exo)
    assert mu == pytest.approx(mu2)
    assert sigma == pytest.approx(sigma2)
    np.testing.assert_allclose(endo_norm[:, 0], endo_norm2[:, 0], atol=1e-6)


def test_stage1_walk_forward_four_stage_purge_embargo() -> None:
    dates = pd.bdate_range("2015-01-02", "2024-03-29")
    horizon, embargo, lookback = 10, 14, 96
    splits = stage1_walk_forward_splits(
        dates,
        horizon=horizon,
        embargo=embargo,
        lookback=lookback,
        val1_fraction=0.5,
    )
    assert len(splits) == 3
    for fw in splits:
        assert isinstance(fw, FourStageFoldWindows)
        pairs = [
            (fw.train_end_idx, fw.val1_end_idx),
            (fw.val1_end_idx, fw.val2_end_idx),
            (fw.val2_end_idx, fw.test_end_idx),
        ]
        for split_a, split_b in pairs:
            assert split_a.size > 0 and split_b.size > 0
            assert int(split_a.max()) + (horizon - 1) + embargo < int(split_b.min())
            labels_a = {i + h for i in split_a for h in range(horizon)}
            labels_b = {i + h for i in split_b for h in range(horizon)}
            assert labels_a.isdisjoint(labels_b)
        assert int(fw.train_end_idx.min()) >= lookback


def test_synchronized_panel_dataset_one_batch_smoke() -> None:
    torch.manual_seed(0)
    calendar = pd.bdate_range("2022-01-03", periods=130)
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    n_tickers = len(tickers)
    lookback, horizon = 96, 10

    spy_df = _make_synthetic_ohlcv(calendar, seed=101, base_price=400.0)
    vix_s = _make_synthetic_vix(calendar, seed=102)
    macro_df = compute_macro_exogenous(spy_df, vix_s, calendar)

    endo_list = []
    tech_list = []
    close_cols = []
    for k, seed in enumerate([201, 202, 203, 204]):
        ohlcv_k = _make_synthetic_ohlcv(calendar, seed=seed, base_price=100.0 + 20.0 * k)
        endo_k, tech_k = compute_orthogonal_basis(ohlcv_k)
        endo_list.append(endo_k.to_numpy(dtype=np.float32))
        tech_list.append(tech_k.to_numpy(dtype=np.float32))
        close_cols.append(ohlcv_k["Close"].to_numpy(dtype=np.float64))

    endo_panel = np.stack(endo_list, axis=1)  # [T, N, 3]
    tech_panel = np.stack(tech_list, axis=1)  # [T, N, 12]
    macro_panel = np.broadcast_to(
        macro_df.to_numpy(dtype=np.float32)[:, None, :],
        (len(calendar), n_tickers, 7),
    ).copy()
    exo_raw_panel = np.concatenate([tech_panel, macro_panel], axis=2)  # [T, N, 19]
    close_panel = np.stack(close_cols, axis=1)  # [T, N]
    is_tradable_panel = np.ones((len(calendar), n_tickers), dtype=bool)

    exo_names = list(EXO_TECH_COLUMNS) + list(EXO_MACRO_COLUMNS)
    train_mask = np.zeros(len(calendar), dtype=bool)
    train_mask[:110] = True
    exo_scaled_panel = RobustExoScaler().fit(exo_raw_panel, exo_names, train_mask).transform(
        exo_raw_panel
    )

    sample_indices = np.array([96, 97, 100, 105], dtype=np.int64)
    dataset = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_panel,
        exo_panel=exo_scaled_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable_panel,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert batch["x_endo"].shape == (2, n_tickers, lookback, 3)
    assert batch["x_endo"].dtype == torch.float32
    assert batch["x_exo"].shape == (2, n_tickers, lookback, 19)
    assert batch["x_exo"].dtype == torch.float32
    assert batch["y"].shape == (2, n_tickers, horizon)
    assert batch["y"].dtype == torch.float32
    assert batch["revin_mu"].shape == (2, n_tickers)
    assert batch["revin_mu"].dtype == torch.float32
    assert batch["revin_sigma"].shape == (2, n_tickers)
    assert batch["revin_sigma"].dtype == torch.float32
    assert batch["is_tradable"].shape == (2, n_tickers)
    assert batch["is_tradable"].dtype == torch.bool
    assert batch["date_idx"].shape == (2,)
    assert batch["date_idx"].dtype == torch.int64

    for key, tensor in batch.items():
        if tensor.is_floating_point():
            assert torch.isfinite(tensor).all(), f"Non-finite values in batch[{key!r}]"

    # Verify exact target formula y_{t+h,k} = ln(P_{t+h,k} / P_{t,k})
    end_idx_0 = int(batch["date_idx"][0].item())
    expected_y0 = np.log(close_panel[end_idx_0 : end_idx_0 + horizon] / close_panel[end_idx_0 - 1]).T
    np.testing.assert_allclose(batch["y"][0].numpy(), expected_y0, rtol=1e-5, atol=1e-6)

    # Zero-future-leakage check: perturbing >= end_idx_0 cannot change item 0 inputs or RevIN stats
    endo_fut = endo_panel.copy()
    exo_fut = exo_scaled_panel.copy()
    close_fut = close_panel.copy()
    endo_fut[end_idx_0:] += 10.0
    exo_fut[end_idx_0:] += 10.0
    close_fut[end_idx_0:] *= 3.0
    ds_fut = SynchronizedPanelDataset(
        calendar=calendar,
        tickers=tickers,
        endo_panel=endo_fut,
        exo_panel=exo_fut,
        close_panel=close_fut,
        is_tradable_panel=is_tradable_panel,
        sample_indices=sample_indices,
        lookback=lookback,
        horizon=horizon,
    )
    item0 = dataset[0]
    item0_fut = ds_fut[0]
    assert torch.equal(item0["x_endo"], item0_fut["x_endo"])
    assert torch.equal(item0["x_exo"], item0_fut["x_exo"])
    assert torch.equal(item0["revin_mu"], item0_fut["revin_mu"])
    assert torch.equal(item0["revin_sigma"], item0_fut["revin_sigma"])

    # Synthetic 1-batch backward gradient check
    proj = torch.nn.Linear(3 + 19, horizon)
    feats = torch.cat([batch["x_endo"], batch["x_exo"]], dim=-1).mean(dim=2)  # [B, N, 22]
    pred = proj(feats)  # [B, N, H]
    assert pred.shape == (2, n_tickers, horizon)
    loss = torch.nn.functional.mse_loss(pred, batch["y"])
    assert torch.isfinite(loss)
    proj.zero_grad(set_to_none=True)
    loss.backward()
    grad_norms = [p.grad.detach().norm().item() for p in proj.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms) and sum(grad_norms) > 0.0
