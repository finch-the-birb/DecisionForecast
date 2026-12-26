"""Unit tests for Wave A slice 2 (v2.4.1): B4/B5 2D target_valid_mask & B7 parallel CAViaR-AS."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import hydra
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from scripts import run_stage1_ood_inference, run_stage1_oos_eval
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import save_stage1_panel_cache
from src.models.baselines_econometric import CAViaRASBaseline, _resolve_n_jobs
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedCRPSWinklerLoss,
)
from src.stage1 import (
    Stage1Output,
    build_clean_golden_forecaster,
    build_synthetic_golden_batch,
)
from src.training.builder import build_stage1_forecaster
from src.training.econometric_runner import (
    _extract_targets_and_masks,
    _fit_frozen_caviar_as,
    _predict_frozen_caviar_with_fitted,
    run_stage1_econometric_fold,
)
from src.training.engine import train_one_epoch
from src.training.evaluator import (
    _calibrate_test_split,
    _score_split_tensors,
    predict_forecaster_split,
)


def _make_panel(
    n_k: int = 3,
    start: str = "2015-01-02",
    end: str = "2023-12-29",
    seed: int = 2026,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, end)
    endo = rng.normal(0.0, 0.015, size=(len(cal), n_k, 3)).astype(np.float32)
    endo[:, :, 1:] = np.abs(endo[:, :, 1:]) + 0.004
    exo = rng.normal(0.0, 1.0, size=(len(cal), n_k, 19)).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(endo[:, :, 0].astype(np.float64), axis=0))
    trad = np.ones((len(cal), n_k), dtype=bool)
    return cal, endo, exo, close, trad


def test_b4_econometric_extract_targets_preserves_partial_horizon_pre_delisting() -> None:
    _, _, _, close, trad = _make_panel(n_k=3, start="2022-01-03", end="2022-06-30", seed=11)
    end_idx = 70
    t_origin = end_idx - 1
    # Ticker 1 halts strictly after h=4: h=0..3 finite, h=4..9 NaN.
    close[end_idx + 4 :, 1] = np.nan
    trad[end_idx + 4 :, 1] = False
    # Ticker 2 has NaN close at origin t_origin -> causally invalid.
    close[t_origin, 2] = np.nan

    targets, valid_mask, tvm = _extract_targets_and_masks(close, trad, np.array([end_idx], dtype=np.int64), horizon=10)
    assert targets.shape == (1, 3, 10)
    assert valid_mask.shape == (1, 3)
    assert tvm.shape == (1, 3, 10) and tvm.dtype == bool

    # Causal origin mask keeps ticker 0 and ticker 1, drops ticker 2.
    assert valid_mask[0].tolist() == [True, True, False]
    assert bool(tvm[0, 0].all())
    assert bool(tvm[0, 1, :4].all())
    assert not bool(tvm[0, 1, 4:].any())
    assert not bool(tvm[0, 2].any())
    assert np.isfinite(targets).all()
    np.testing.assert_allclose(targets[0, 1, 4:], 0.0, atol=0.0)
    expected_h1_4 = np.log(close[end_idx : end_idx + 4, 1] / close[t_origin, 1])
    np.testing.assert_allclose(targets[0, 1, :4], expected_h1_4, atol=1e-12)


def test_b4_econometric_runner_exports_2d_target_valid_mask_and_date_idx(tmp_path: Path) -> None:
    cal, endo, exo, close, trad = _make_panel(n_k=2, seed=21)
    cache_p = tmp_path / "panel.npz"
    save_stage1_panel_cache(
        cache_p,
        {
            "calendar": cal,
            "tickers": np.array(["AAA", "BBB"]),
            "endo_panel": endo,
            "exo_panel": exo,
            "close_panel": close,
            "is_tradable_panel": trad,
        },
    )
    out_dir = tmp_path / "econ_out"
    metrics = run_stage1_econometric_fold(
        "qr_ridge",
        data_root=tmp_path / "unused",
        panel_cache=cache_p,
        output_dir=out_dir,
        run_id="b4_qr_f3",
        runs_dir=tmp_path / "runs",
        fold_id=3,
        lookback=60,
        horizon=10,
        qr_max_iter=10,
        max_train_windows=20,
        max_eval_windows=6,
    )
    assert "cal_crps" in metrics
    for fname, exp_t in (
        ("val1_predictions.pt", 6),
        ("embargo_predictions.pt", 23),
        ("val2_predictions.pt", 6),
        ("test_predictions.pt", 6),
    ):
        pt = torch.load(out_dir / fname, map_location="cpu", weights_only=True)
        assert "target_valid_mask" in pt and "date_idx" in pt
        assert pt["target_valid_mask"].shape == (exp_t, 2, 10)
        assert pt["target_valid_mask"].dtype == torch.bool
        assert pt["date_idx"].shape == (exp_t,)
        assert pt["date_idx"].dtype == torch.int64


def test_b5_engine_train_one_epoch_masks_with_2d_target_valid_mask() -> None:
    base_batch = build_synthetic_golden_batch(seed=7, batch_size=2)
    # Build one panel item [N=2, L, C] so DataLoader(..., batch_size=1) yields [B=1, N=2, L, C].
    panel_a = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in base_batch.items()}
    panel_a["date_idx"] = torch.tensor(65, dtype=torch.int64)
    panel_a["y"] = torch.randn((2, 10), generator=torch.Generator().manual_seed(99)) * 0.02
    tvm = torch.ones_like(panel_a["y"], dtype=torch.bool)
    tvm[1, 4:] = False  # Pre-delisting partial horizon mask
    panel_a["target_valid_mask"] = tvm

    panel_b = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in panel_a.items()}
    # Perturb targets strictly where target_valid_mask is False.
    panel_b["y"][~tvm] = 123.45

    crit = ScaleNormalizedCRPSWinklerLoss(quantiles=STAGE1_QUANTILES, use_huber=False)
    m_a = build_clean_golden_forecaster("dlinear", "none", "naive_mean", seed=13, init_weights_path=None)
    m_b = build_clean_golden_forecaster("dlinear", "none", "naive_mean", seed=13, init_weights_path=None)
    opt_a = torch.optim.SGD(m_a.parameters(), lr=1e-3)
    opt_b = torch.optim.SGD(m_b.parameters(), lr=1e-3)

    st_a = train_one_epoch(m_a, DataLoader(cast(Dataset[Any], [panel_a]), batch_size=1), opt_a, crit, torch.device("cpu"), amp_bf16=False)
    st_b = train_one_epoch(m_b, DataLoader(cast(Dataset[Any], [panel_b]), batch_size=1), opt_b, crit, torch.device("cpu"), amp_bf16=False)

    assert st_a["loss"] == pytest.approx(st_b["loss"], abs=1e-7)
    for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, atol=1e-7, rtol=1e-7)


class _HReprWrapper(torch.nn.Module):
    """Minimal wrapper exposing ``out.h_repr`` without modifying ``src/stage1``."""

    def __init__(self, inner: torch.nn.Module, d_repr: int = 8) -> None:
        super().__init__()
        self.inner = inner
        self.fusion = inner.fusion
        self.text_aggregator = getattr(inner, "text_aggregator", None)
        self.d_repr = d_repr

    def forward_panel(self, *args: Any, **kwargs: Any) -> Any:
        out: Stage1Output = cast(Any, self.inner).forward_panel(*args, **kwargs)
        b_sz, n_sz = out.q_hat.shape[:2]
        h_repr = torch.arange(b_sz * n_sz * self.d_repr, dtype=torch.float32).reshape(b_sz, n_sz, self.d_repr)
        return SimpleNamespace(q_hat=out.q_hat, sigma_h=out.sigma_h, valid_mask=out.valid_mask, diagnostics=out.diagnostics, h_repr=h_repr)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out: Stage1Output = cast(Any, self.inner).forward(*args, **kwargs)
        b_sz = out.q_hat.shape[0]
        h_repr = torch.arange(b_sz * self.d_repr, dtype=torch.float32).reshape(b_sz, self.d_repr)
        return SimpleNamespace(q_hat=out.q_hat, sigma_h=out.sigma_h, valid_mask=out.valid_mask, diagnostics=out.diagnostics, h_repr=h_repr)


def test_b5_evaluator_and_ood_inference_export_h_repr_news_and_3d_mask() -> None:
    cal, endo, exo, close, trad = _make_panel(n_k=2, start="2022-01-03", end="2022-06-30", seed=31)
    n_dates = len(cal)
    bag_embs = np.zeros((n_dates, 2, 2, 16), dtype=np.float32)
    bag_mask = np.zeros((n_dates, 2, 2), dtype=bool)
    msg_cnt = np.zeros((n_dates, 2), dtype=np.int64)
    # Give ticker 0 news at origin 64 (sample end_idx=65) and ticker 1 no news.
    bag_embs[64, 0, 0] = 0.5
    bag_mask[64, 0, 0] = True
    msg_cnt[64, 0] = 3
    # Halt ticker 1 after h=3 from end_idx=65.
    close[65 + 3 :, 1] = np.nan
    trad[65 + 3 :, 1] = False

    store = IndexedTextBagStore.from_dense_arrays(bag_embs, bag_mask, msg_cnt, storage_dtype="float32")
    ds = SynchronizedPanelDataset(
        calendar=cal,
        tickers=["AAA", "BBB"],
        endo_panel=endo,
        exo_panel=exo,
        close_panel=close,
        is_tradable_panel=trad,
        sample_indices=[65, 66],
        lookback=60,
        horizon=10,
        text_bag_mode="indexed",
        text_bag_store=store,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name="config",
            overrides=["backbone=dlinear", "fusion=msgca", "aggregator=naive_mean", "data.fold=1"],
        )
    base_fc = build_stage1_forecaster(cfg, cache_meta={"raw_dim": 16, "embedding_provider": "dummy"})
    wrapped = _HReprWrapper(base_fc, d_repr=6)

    ev_bundle = predict_forecaster_split(cast(Any, wrapped), loader, torch.device("cpu"), amp_bf16=False)
    ood_bundle = run_stage1_ood_inference.predict_split_with_target_mask(cast(Any, wrapped), loader, torch.device("cpu"), amp_bf16=False)

    for b in (ev_bundle, ood_bundle):
        assert b["target_valid_mask"].shape == (2, 2, 10)
        assert b["target_valid_mask"][0, 1, :3].all().item() is True
        assert (~b["target_valid_mask"][0, 1, 3:]).all().item() is True
        assert b["date_idx"].tolist() == [65, 66]
        assert b["h_repr"].shape == (2, 2, 6) and b["h_repr"].dtype == torch.float32
        assert b["msg_count"].shape == (2, 2) and b["msg_count"].dtype == torch.float32
        assert b["day_has_news"].shape == (2, 2) and b["day_has_news"].dtype == torch.bool
        assert float(b["msg_count"][0, 0].item()) == 3.0
        assert float(b["msg_count"][0, 1].item()) == 0.0
        assert b["day_has_news"][0].tolist() == [True, False]

    # Verify _score_split_tensors masks out perturbed targets where target_valid_mask is False.
    crit = ScaleNormalizedCRPSWinklerLoss(quantiles=STAGE1_QUANTILES, use_huber=False)
    ev_perturbed = dict(ev_bundle)
    ev_perturbed["targets"] = ev_bundle["targets"].clone()
    ev_perturbed["targets"][~ev_bundle["target_valid_mask"]] = 99.0
    m1 = _score_split_tensors(ev_bundle, crit, torch.device("cpu"), quantiles=STAGE1_QUANTILES, alpha=0.10)
    m2 = _score_split_tensors(ev_perturbed, crit, torch.device("cpu"), quantiles=STAGE1_QUANTILES, alpha=0.10)
    assert m1["loss_total"] == pytest.approx(m2["loss_total"], abs=1e-6)
    assert m1["crps_norm"] == pytest.approx(m2["crps_norm"], abs=1e-6)
    assert m1["crps"] == pytest.approx(m2["crps"], abs=1e-6)


def test_b5_oos_eval_date_idx_end_idx_target_mask_and_mc_default(tmp_path: Path) -> None:
    parser = run_stage1_oos_eval.build_parser()
    args = parser.parse_args(["--run-id", "test_mc", "--model-spec", f"m={tmp_path}"])
    assert args.mc_samples == 2500

    assert run_stage1_oos_eval._extract_bundle_end_idx({"date_idx": torch.tensor([10, 11])}, 2) is not None
    assert run_stage1_oos_eval._extract_bundle_end_idx({"end_idx": np.array([10, 11], dtype=np.int64)}, 2) is not None
    np.testing.assert_array_equal(
        cast(np.ndarray, run_stage1_oos_eval._extract_bundle_end_idx({"date_idx": torch.tensor([100, 101])}, 2)),
        np.array([100, 101], dtype=np.int64),
    )

    # Create fold directory with explicit 2D target_valid_mask and date_idx on val2, and legacy bundle on test.
    fold_dir = tmp_path / "fold1"
    fold_dir.mkdir(parents=True, exist_ok=True)
    t_v2, t_te, n_k, n_h, n_q = 4, 5, 2, 10, len(STAGE1_QUANTILES)
    q_v2 = torch.zeros((t_v2, n_k, n_h, n_q), dtype=torch.float64)
    y_v2 = torch.zeros((t_v2, n_k, n_h), dtype=torch.float64)
    v_v2 = torch.ones((t_v2, n_k), dtype=torch.bool)
    tvm_v2 = torch.ones((t_v2, n_k, n_h), dtype=torch.bool)
    tvm_v2[2, 1, 4:] = False  # Partial horizon kept alive
    tvm_v2[3, 1, :] = False   # Completely dead row dropped

    q_te = torch.zeros((t_te, n_k, n_h, n_q), dtype=torch.float64)
    y_te = torch.zeros((t_te, n_k, n_h), dtype=torch.float64)
    y_te[1, 0, 5:] = float("nan")  # Legacy partial-horizon NaN
    y_te[2, 0, :] = float("nan")   # Legacy all-NaN row
    v_te = torch.ones((t_te, n_k), dtype=torch.bool)

    torch.save(
        {
            "preds": q_v2,
            "targets": y_v2,
            "valid_mask": v_v2,
            "target_valid_mask": tvm_v2,
            "date_idx": torch.arange(100, 100 + t_v2, dtype=torch.int64),
        },
        fold_dir / "val2_predictions.pt",
    )
    torch.save(
        {
            "preds": q_te,
            "targets": y_te,
            "valid_mask": v_te,
            "end_idx": torch.arange(200, 200 + t_te, dtype=torch.int64),
        },
        fold_dir / "test_predictions.pt",
    )

    loaded = run_stage1_oos_eval._load_model_folds([fold_dir])
    assert len(loaded) == 1
    f0 = loaded[0]
    assert f0.cal_end_idx is not None and f0.cal_end_idx.tolist() == [100, 101, 102, 103]
    assert f0.test_end_idx is not None and f0.test_end_idx.tolist() == [200, 201, 202, 203, 204]
    # Partial-horizon bars stay True; completely dead rows become False.
    assert bool(f0.val2_valid[2, 1]) is True
    assert bool(f0.val2_valid[3, 1]) is False
    assert bool(f0.test_valid[1, 0]) is True
    assert bool(f0.test_valid[2, 0]) is False
    # Zero-filled targets where target_valid_mask is False must be masked to NaN before FoldPredictions.
    assert np.isnan(f0.val2_targets[2, 1, 4:]).all()
    assert np.isfinite(f0.val2_targets[2, 1, :4]).all()
    assert np.isnan(f0.val2_targets[3, 1, :]).all()
    assert np.isnan(f0.test_targets[1, 0, 5:]).all()
    assert np.isfinite(f0.test_targets[1, 0, :5]).all()
    assert np.isnan(f0.test_targets[2, 0, :]).all()

    # Verify _calibrate_test_split masks zero-filled tvm=False horizons to NaN (without mutating bundle targets).
    z_q = np.linspace(-0.02, 0.02, n_q, dtype=np.float64)
    q_cal = torch.from_numpy(np.broadcast_to(z_q, (8, 2, n_h, n_q)).copy())
    y_cal = torch.zeros((8, 2, n_h), dtype=torch.float64)
    sig_cal = torch.full((8, 2, n_h), 0.01, dtype=torch.float64)
    v_cal = torch.ones((8, 2), dtype=torch.bool)
    tvm_cal = torch.ones((8, 2, n_h), dtype=torch.bool)
    tvm_cal[6:, 1, 4:] = False
    y_cal_fake = y_cal.clone()
    y_cal_fake[~tvm_cal] = 0.0  # Fake zero-filled targets (as emitted by SynchronizedPanelDataset)
    y_cal_alt = y_cal.clone()
    y_cal_alt[~tvm_cal] = 99.0  # Distinct invalid values that must have zero effect when masked to NaN
    b_zero = {"preds": q_cal, "targets": y_cal_fake, "valid_mask": v_cal, "target_valid_mask": tvm_cal, "sigma_panel": sig_cal, "sigma_h": sig_cal}
    b_alt = {"preds": q_cal, "targets": y_cal_alt, "valid_mask": v_cal, "target_valid_mask": tvm_cal, "sigma_panel": sig_cal, "sigma_h": sig_cal}
    cfg_cal = {"mode": "asymmetric_cqr_aci", "alpha": 0.10, "gamma": 0.0, "window_size": 8, "score_scale_mode": "sigma", "tail_mode": "flat"}
    res_z, m_z = _calibrate_test_split(b_zero, b_zero, quantiles=STAGE1_QUANTILES, cal_cfg=cfg_cal)
    res_a, m_a = _calibrate_test_split(b_alt, b_alt, quantiles=STAGE1_QUANTILES, cal_cfg=cfg_cal)
    assert res_z.quantiles_cal is not None and res_a.quantiles_cal is not None
    np.testing.assert_allclose(res_z.quantiles_cal, res_a.quantiles_cal, atol=1e-12, rtol=0.0)
    assert m_z["cal_crps"] == pytest.approx(m_a["cal_crps"], abs=1e-12)
    # Bundle targets tensor itself must remain untouched.
    assert float(b_zero["targets"][6, 1, 5].item()) == 0.0
    assert float(b_alt["targets"][6, 1, 5].item()) == 99.0

    # Direct check of legacy fallback helper.
    fb = run_stage1_oos_eval._extract_bundle_target_valid_mask(
        {}, v_te.numpy(), y_te.numpy(),
    )
    assert fb.shape == (t_te, n_k, n_h)
    assert bool(fb[1, 0, :5].all()) and not bool(fb[1, 0, 5:].any())
    assert not bool(fb[2, 0].any())


def test_b7_caviar_as_parallel_bit_exact_parity() -> None:
    expected_auto = min(os.cpu_count() or 1, 8)
    assert _resolve_n_jobs(None) == expected_auto
    assert _resolve_n_jobs(-1) == expected_auto
    assert _resolve_n_jobs(1) == 1
    assert _resolve_n_jobs(2) == 2
    with pytest.raises(ValueError):
        _resolve_n_jobs(0)
    with pytest.raises(ValueError):
        _resolve_n_jobs(-2)

    rng = np.random.default_rng(123)
    rets_panel = rng.normal(0.0005, 0.015, size=(120, 3)).astype(np.float64)
    trad_panel = np.ones_like(rets_panel, dtype=bool)
    quantiles = (0.05, 0.50, 0.95)

    # Panel fit/predict parity: n_jobs=1 vs n_jobs=2.
    m1 = CAViaRASBaseline(horizon=4, quantiles=quantiles, n_jobs=1).fit(rets_panel, is_tradable=trad_panel)
    m2 = CAViaRASBaseline(horizon=4, quantiles=quantiles, n_jobs=2).fit(rets_panel, is_tradable=trad_panel)
    p1 = m1.predict(rets_panel, is_tradable=trad_panel)
    p2 = m2.predict(rets_panel, is_tradable=trad_panel)
    assert p1.shape == (3, 4, 3) and p2.shape == (3, 4, 3)
    assert np.isfinite(p1).all() and np.all(np.diff(p1, axis=-1) >= 0.0)
    np.testing.assert_allclose(p1, p2, atol=1e-12, rtol=0.0)

    # 1D fit_predict parity: n_jobs=1 vs n_jobs=2.
    fp1 = CAViaRASBaseline(horizon=4, quantiles=quantiles, n_jobs=1).fit_predict(rets_panel[:, 0])
    fp2 = CAViaRASBaseline(horizon=4, quantiles=quantiles, n_jobs=2).fit_predict(rets_panel[:, 0])
    assert fp1.shape == (4, 3)
    np.testing.assert_allclose(fp1, fp2, atol=1e-12, rtol=0.0)

    # Frozen econometric_runner helper parity: n_jobs=1 vs n_jobs=2.
    endo = np.zeros((120, 3, 3), dtype=np.float32)
    endo[:, :, 0] = rets_panel.astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(rets_panel, axis=0))
    ev_idx = np.array([100, 105, 110], dtype=np.int64)
    s1 = _fit_frozen_caviar_as(endo, trad_panel, 95, 4, quantiles, n_jobs=1)
    s2 = _fit_frozen_caviar_as(endo, trad_panel, 95, 4, quantiles, n_jobs=2)
    out1, _, _ = _predict_frozen_caviar_with_fitted(s1, endo, close, trad_panel, ev_idx, 4, len(quantiles))
    out2, _, _ = _predict_frozen_caviar_with_fitted(s2, endo, close, trad_panel, ev_idx, 4, len(quantiles))
    np.testing.assert_allclose(out1, out2, atol=1e-12, rtol=0.0)
