"""Sprint 4.12 smoke tests for timexer_m1_1_scalehead, L={20,60,120} lookback grid, Hawkes M3 LowRank, causal recency weights, and SWA."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import scripts.run_stage1_econometric as eco_mod
import scripts.run_stage1_matrix as matrix_mod
from scripts.compare_runs import load_run_summary
from scripts.run_stage1_matrix import SPECS_BY_NAME, build_stage1_matrix_jobs
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    save_clean_universe_manifest,
    save_stage1_panel_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.models.baselines_neural import iTransformerQR
from src.models.text_mil import GatedAttentionMILTextEncoder
from src.models.timexer_qr import LowRankResidualMoEHead, TimeXerQR
from src.training.train import (
    _average_state_dicts,
    _build_stage1_optimizer,
    _unpack_panel_batch,
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    compute_causal_train_recency_weights,
    evaluate_stage1_panel,
    make_panel_loader,
    run_stage1_training,
    train_stage1_epoch,
)
from src.utils.seed import set_seed

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_synthetic_panel_loaders(
    *,
    seed: int = 412,
    n_dates: int = 200,
    n_tickers: int = 3,
    lookback: int = 60,
    horizon: int = 10,
    batch_size: int = 4,
    mask_some_tradable: bool = False,
) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-06-01", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    sigma_true = 0.015
    rets = rng.normal(0.0, sigma_true, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))

    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = sigma_true
    endo_panel[..., 2] = sigma_true
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)
    if mask_some_tradable:
        is_tradable[lookback + 2, 0] = False

    def _make_ds(indices: np.ndarray) -> SynchronizedPanelDataset:
        return SynchronizedPanelDataset(
            calendar=dates,
            tickers=tickers,
            endo_panel=endo_panel,
            exo_panel=exo_panel,
            close_panel=close_panel,
            is_tradable_panel=is_tradable,
            sample_indices=indices,
            lookback=lookback,
            horizon=horizon,
            revin_vol_mode="gjr_ewma",
            zero_drift_denorm=True,
            har_mode="stationary_log_ratio",
        )

    t0 = max(lookback, 120)
    train_loader = make_panel_loader(
        _make_ds(np.arange(t0, t0 + 12, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val1_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 16, t0 + 32, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val2_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 32, t0 + 48, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = make_panel_loader(
        _make_ds(np.arange(t0 + 48, t0 + 60, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val1_loader, val2_loader, test_loader


def _make_ohlcv_df(dates: pd.DatetimeIndex, *, seed: int, base_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(0.0002, 0.014, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    spread = np.abs(rng.normal(0.006, 0.003, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    volume = rng.integers(100_000, 1_500_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _build_synthetic_multimodal_caches_with_timing(
    data_root: Path,
    *,
    tickers: list[str],
    fold_id: int = 1,
    ticker_set: str = "dev",
) -> None:
    dates = pd.bdate_range("2019-01-02", "2021-12-31")
    spy_df = _make_ohlcv_df(dates, seed=10, base_price=350.0)
    rng = np.random.default_rng(11)
    vix_s = pd.Series(
        np.clip(18.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(dates)))), 9.0, 80.0),
        index=dates,
        name="VIX",
    )
    ticker_frames = {
        t: _make_ohlcv_df(dates, seed=20 + i, base_price=100.0 + 15.0 * i)
        for i, t in enumerate(tickers)
    }
    panel = build_stage1_panel_arrays(
        ticker_frames,
        spy_df,
        vix_s,
        tickers,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
    )
    save_stage1_panel_cache(stage1_panel_cache_path(data_root, ticker_set, fold_id), panel)

    cal = pd.DatetimeIndex(panel["calendar"])
    news_by_ticker = {
        t: pd.DataFrame(
            {
                "Date": [
                    f"{cal[idx].strftime('%Y-%m-%d')}T14:30:00-05:00"
                    for idx in (100, 120, 260, 420, 560)
                ],
                "Lsa_summary": [f"{t} summary article {j} beats guidance" for j in range(5)],
                "Article_title": [f"{t} headline {j}" for j in range(5)],
            }
        )
        for t in tickers
    }

    def fake_encoder(texts: list[str] | tuple[str, ...]) -> np.ndarray:
        arr = np.zeros((len(texts), 768), dtype=np.float32)
        for i in range(len(texts)):
            arr[i] = np.float32(0.1 * ((i % 5) + 1))
        return arr

    text_cache = build_fold_text_bag_cache(
        news_by_ticker,
        cal,
        tickers,
        fold_id=fold_id,
        encoder_fn=fake_encoder,  # type: ignore[arg-type]
        max_articles_per_day=2,
    )
    mask = np.asarray(text_cache["bag_mask"], dtype=bool)
    bag_age_hours = np.where(mask, np.float32(6.5), np.float32(0.0))
    bag_is_offhours = np.zeros_like(bag_age_hours, dtype=np.float32)
    bag_is_offhours[..., 0] = np.where(mask[..., 0], np.float32(1.0), np.float32(0.0))

    text_cache_path = stage1_text_bag_cache_path(
        data_root, ticker_set, fold_id, layer_mode="layer11"
    )
    text_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        text_cache_path,
        calendar=np.asarray(cal.strftime("%Y-%m-%d"), dtype=str),
        tickers=np.asarray(tickers, dtype=str),
        fold_id=np.asarray(fold_id, dtype=np.int64),
        layer_mode=np.asarray("layer11", dtype=str),
        bag_embs=np.asarray(text_cache["bag_embs"], dtype=np.float32),
        bag_mask=mask,
        msg_count=np.asarray(text_cache["msg_count"], dtype=np.int64),
        bag_age_hours=bag_age_hours,
        bag_is_offhours=bag_is_offhours,
    )


def test_sprint412_timexer_m1_1_scalehead_capped_run_and_step0_update_damping(
    tmp_path: Path,
) -> None:
    """Verify timexer_m1_1_scalehead 2-epoch run, HorizonScaleHead, FZ0 tail health, and step-0 update damping."""
    train_loader, val1_loader, val2_loader, test_loader = _make_synthetic_panel_loaders(seed=412)

    spec_scale = SPECS_BY_NAME["timexer_m1_1_scalehead"]
    spec_unscaled = SPECS_BY_NAME["timexer_m1_1"]
    spec_scale_har = SPECS_BY_NAME["timexer_m1_1_scalehead_har"]

    cfg_scale = _compose_cfg(["data=fnspid_stage1", *spec_scale.overrides])
    cfg_unscaled = _compose_cfg(["data=fnspid_stage1", *spec_unscaled.overrides])
    cfg_scale_har = _compose_cfg(["data=fnspid_stage1", *spec_scale_har.overrides])

    # Verify HorizonScaleHead + HAR wiring and decoupled optimizer LRs
    set_seed(42)
    m_scale = build_model(cfg_scale)
    assert isinstance(m_scale, TimeXerQR)
    assert m_scale.use_horizon_scale_head is True
    assert m_scale.horizon_scale_head is not None
    assert m_scale.linear_har_proj is None

    m_scale_har = build_model(cfg_scale_har)
    assert isinstance(m_scale_har, TimeXerQR)
    assert m_scale_har.horizon_scale_head is not None
    assert m_scale_har.linear_har_proj is not None

    opt_scale, _ = _build_stage1_optimizer(cfg_scale, m_scale, None)
    assert len(opt_scale.param_groups) == 2
    assert opt_scale.param_groups[0]["lr"] == pytest.approx(2.0e-4)
    assert opt_scale.param_groups[1]["lr"] == pytest.approx(2.0e-5)

    # Compare step-0 effective update lr * head_lr_mult * grad_norm against unscaled timexer_m1_1
    first_batch = next(iter(train_loader))

    def _measure_step0_effective_update(cfg_in: Any, *, unscaled_head_mult: bool = False) -> float:
        set_seed(42)
        mod = build_model(cfg_in)
        assert isinstance(mod, TimeXerQR)
        crit = build_stage1_loss(cfg_in)
        unpacked = _unpack_panel_batch(first_batch, None, torch.device("cpu"))
        preds = mod.forward_panel(
            unpacked.x_endo,
            x_exo=unpacked.x_exo,
            revin_mu=unpacked.revin_mu,
            revin_sigma=unpacked.revin_sigma,
            gjr_cum_sigma=unpacked.gjr_cum_sigma,
            regime_stats=unpacked.regime_stats,
            har_features=unpacked.har_features,
            is_tradable=unpacked.is_tradable,
        )
        loss, _ = crit(
            preds,
            unpacked.y,
            valid_mask=unpacked.is_tradable,
            scale_sigma=unpacked.anchor_gjr_sigma,
        )
        loss.backward()
        assert mod.head is not None
        head_grad_sq = sum(
            float(p.grad.detach().float().pow(2).sum().item())
            for p in mod.head.parameters()
            if p.grad is not None
        )
        head_grad_norm = math.sqrt(head_grad_sq)
        lr_val = float(cfg_in.train.lr)
        eff_mult = 1.0 if unscaled_head_mult else float(cfg_in.train.head_lr_mult)
        return lr_val * eff_mult * head_grad_norm

    eff_update_scalehead = _measure_step0_effective_update(cfg_scale)
    eff_update_m1_1_default = _measure_step0_effective_update(cfg_unscaled)
    eff_update_m1_1_unscaled = _measure_step0_effective_update(
        cfg_unscaled, unscaled_head_mult=True
    )
    assert eff_update_scalehead > 0.0
    assert eff_update_scalehead < eff_update_m1_1_default
    assert eff_update_scalehead < eff_update_m1_1_unscaled

    # Run 2-epoch synthetic capped training for timexer_m1_1_scalehead
    run_id = "sprint412_m1_1_scalehead_smoke"
    out_dir = tmp_path / run_id
    runs_dir = tmp_path / "runs"
    with open_dict(cfg_scale):
        cfg_scale.train.seed = 42
        cfg_scale.train.epochs = 2
        cfg_scale.train.batch_size = 4
        cfg_scale.train.num_workers = 0
        cfg_scale.train.device = "cpu"
        cfg_scale.train.mlflow.enabled = False
        cfg_scale.paths.output_dir = str(out_dir)
        cfg_scale.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg_scale.paths.runs_dir = str(runs_dir)
        cfg_scale.experiment.run_id = run_id

    assert cfg_scale.train.get("allow_epoch0_checkpoint", None) is None
    combined = run_stage1_training(
        cfg_scale,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())
    assert combined["best_epoch"] >= 1.0
    assert combined["epochs_trained"] == pytest.approx(2.0)
    assert math.isfinite(combined["cal_fz0"])
    assert combined["cal_fz0"] < 0.0
    assert combined["cal_fz0_clipped_rate"] == pytest.approx(0.0)
    assert combined["val1_crossing_rate"] == pytest.approx(0.0)
    assert "swa_n_averaged" not in combined

    summary = load_run_summary(runs_dir / run_id / "summary.json")
    assert summary.status_label == "OK"


@pytest.mark.parametrize(
    ("lookback", "patch_len", "patch_stride", "want_patches"),
    [
        (20, 5, 5, 4),
        (60, 10, 5, 11),
        (120, 20, 10, 11),
    ],
)
def test_sprint412_lookback_grid_forward_backward_smoke(
    lookback: int,
    patch_len: int,
    patch_stride: int,
    want_patches: int,
) -> None:
    """Verify forward/backward across L in {20, 60, 120} for LowRank no_har, ScaleHead, and iTransformerQR."""
    train_loader, _, _, _ = _make_synthetic_panel_loaders(
        seed=500 + lookback,
        lookback=lookback,
        batch_size=2,
    )
    batch = next(iter(train_loader))

    lowrank_spec_name = f"timexer_m1_lowrank_L{lookback}_no_har"
    scalehead_spec_name = (
        "timexer_m1_1_scalehead"
        if lookback == 60
        else f"timexer_m1_1_scalehead_L{lookback}"
    )
    it_overrides = (
        list(SPECS_BY_NAME[f"itransformer_qr_L{lookback}"].overrides)
        if f"itransformer_qr_L{lookback}" in SPECS_BY_NAME
        else [
            "model=itransformer_qr",
            f"data.lookback_T={lookback}",
            "train.val_metric=crps_norm",
            "train.calibration.score_scale_mode=sigma",
            "train.calibration.tail_mode=proportional",
        ]
    )

    family_overrides: list[tuple[str, list[str]]] = [
        ("lowrank_no_har", list(SPECS_BY_NAME[lowrank_spec_name].overrides)),
        ("m1_1_scalehead", list(SPECS_BY_NAME[scalehead_spec_name].overrides)),
        ("itransformer_qr", it_overrides),
    ]

    for tag, ovs in family_overrides:
        set_seed(77)
        cfg = _compose_cfg(["data=fnspid_stage1", *ovs])
        model = build_model(cfg)
        criterion = build_stage1_loss(cfg)

        if tag in ("lowrank_no_har", "m1_1_scalehead"):
            assert isinstance(model, TimeXerQR)
            assert model.seq_len == lookback
            assert model.patch_len == patch_len
            assert model.patch_stride == patch_stride
            assert model.n_patches == want_patches
            assert (model.n_patches - 1) * model.patch_stride + model.patch_len == lookback
            if tag == "lowrank_no_har":
                assert model.use_har_features is False
            else:
                assert model.horizon_scale_head is not None
        else:
            assert isinstance(model, iTransformerQR)
            assert model.seq_len == lookback

        model.train()
        unpacked = _unpack_panel_batch(batch, None, torch.device("cpu"))
        preds = (
            model.forward_panel(
                unpacked.x_endo,
                x_exo=unpacked.x_exo,
                revin_mu=unpacked.revin_mu,
                revin_sigma=unpacked.revin_sigma,
                gjr_cum_sigma=unpacked.gjr_cum_sigma,
                regime_stats=unpacked.regime_stats,
                har_features=unpacked.har_features,
                anchor_mu=unpacked.anchor_mu,
                anchor_sigma=unpacked.anchor_sigma,
                anchor_gjr_mu=unpacked.anchor_gjr_mu,
                anchor_z_q=unpacked.anchor_z_q,
                is_tradable=unpacked.is_tradable,
            )
            if isinstance(model, TimeXerQR)
            else model.forward_panel(
                unpacked.x_endo,
                x_exo=unpacked.x_exo,
                revin_mu=unpacked.revin_mu,
                revin_sigma=unpacked.revin_sigma,
            )
        )
        assert preds.shape == (2, 3, 10, 15)
        assert torch.isfinite(preds).all()

        loss, _ = criterion(
            preds,
            unpacked.y,
            valid_mask=unpacked.is_tradable,
            scale_sigma=unpacked.anchor_gjr_sigma,
        )
        if isinstance(model, TimeXerQR):
            aux_loss, _ = model.compute_aux_loss(valid_mask=unpacked.is_tradable)
            loss = loss + aux_loss
        assert torch.isfinite(loss)
        loss.backward()

        grad_norms = [
            float(p.grad.detach().norm().item())
            for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]
        assert len(grad_norms) > 0
        assert all(math.isfinite(g) for g in grad_norms)
        assert sum(grad_norms) > 0.0

        model.eval()
        with torch.no_grad():
            eval_preds = (
                model.forward_panel(
                    unpacked.x_endo,
                    x_exo=unpacked.x_exo,
                    revin_mu=unpacked.revin_mu,
                    revin_sigma=unpacked.revin_sigma,
                    gjr_cum_sigma=unpacked.gjr_cum_sigma,
                    regime_stats=unpacked.regime_stats,
                    har_features=unpacked.har_features,
                    anchor_mu=unpacked.anchor_mu,
                    anchor_sigma=unpacked.anchor_sigma,
                    anchor_gjr_mu=unpacked.anchor_gjr_mu,
                    anchor_z_q=unpacked.anchor_z_q,
                    is_tradable=unpacked.is_tradable,
                )
                if isinstance(model, TimeXerQR)
                else model.forward_panel(
                    unpacked.x_endo,
                    x_exo=unpacked.x_exo,
                    revin_mu=unpacked.revin_mu,
                    revin_sigma=unpacked.revin_sigma,
                )
            )
        assert bool((eval_preds[..., 1:] >= eval_preds[..., :-1] - 1e-7).all())


def test_sprint412_recency_halflife_causality_and_val1_invariance() -> None:
    """Verify causal Train recency weights (w_recent > w_old, mean == 1.0), tradable masking, and untouched Val-1."""
    train_indices = torch.arange(120, 180, dtype=torch.int64)
    weights = compute_causal_train_recency_weights(train_indices, train_indices, halflife_days=30.0)
    assert weights.shape == (60,)
    assert torch.isfinite(weights).all()
    assert float(weights.mean().item()) == pytest.approx(1.0, abs=1e-6)
    # Strictly monotone increasing from oldest Train window to newest Train window
    assert bool((weights[1:] > weights[:-1]).all())
    # Exact 30-day halflife ratio check: age=0 vs age=30 has ratio 2.0
    w_pair = compute_causal_train_recency_weights(
        torch.tensor([149, 179], dtype=torch.int64),
        train_indices,
        halflife_days=30.0,
    )
    assert float((w_pair[1] / w_pair[0]).item()) == pytest.approx(2.0, rel=1e-6)

    train_loader, val1_loader, _, _ = _make_synthetic_panel_loaders(
        seed=413,
        lookback=60,
        batch_size=4,
        mask_some_tradable=True,
    )
    cfg = _compose_cfg(["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_1_scalehead"].overrides])
    criterion = build_stage1_loss(cfg)

    # Val-1 evaluation is 100% invariant to recency_halflife_days
    set_seed(42)
    m_ref = build_model(cfg)
    val1_unweighted = evaluate_stage1_panel(m_ref, None, val1_loader, criterion, torch.device("cpu"))
    with open_dict(cfg):
        cfg.train.recency_halflife_days = 30.0
    val1_with_cfg = evaluate_stage1_panel(m_ref, None, val1_loader, criterion, torch.device("cpu"))
    for k, v in val1_unweighted.items():
        assert val1_with_cfg[k] == pytest.approx(v, abs=0.0, rel=0.0)

    # Compare 1 training epoch unweighted vs huge halflife (parity) vs halflife=30.0 (recency shift)
    def _run_one_epoch(halflife: float | None) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        set_seed(99)
        mod = build_model(cfg)
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        stats = train_stage1_epoch(
            mod,
            None,
            train_loader,
            opt,
            criterion,
            torch.device("cpu"),
            recency_halflife_days=halflife,
        )
        return stats, {k: v.detach().clone() for k, v in mod.state_dict().items()}

    stats_none, sd_none = _run_one_epoch(None)
    stats_inf, sd_inf = _run_one_epoch(1.0e12)
    stats_rec30, sd_rec30 = _run_one_epoch(30.0)

    assert stats_inf["l_huber"] == pytest.approx(stats_none["l_huber"], rel=1e-5, abs=1e-6)
    for k in sd_none:
        torch.testing.assert_close(sd_inf[k], sd_none[k], atol=1e-5, rtol=1e-5)

    assert all(math.isfinite(v) for v in stats_rec30.values())
    param_diff = sum(float((sd_rec30[k] - sd_none[k]).abs().sum().item()) for k in sd_none)
    assert param_diff > 1e-6


def test_sprint412_swa_last_k_averaging_and_hawkes_m3_end_to_end(tmp_path: Path) -> None:
    """Verify swa_last_k=2 checkpoint averaging and timexer_m3_lowrank_L60_hawkes end-to-end summary telemetry."""
    # 1) Unit check on _average_state_dicts preserving int/bool buffers from #1 best state
    sd_1 = {
        "w": torch.tensor([2.0, 4.0], dtype=torch.float32),
        "step_count": torch.tensor(7, dtype=torch.int64),
        "flag": torch.tensor(True, dtype=torch.bool),
    }
    sd_2 = {
        "w": torch.tensor([6.0, 8.0], dtype=torch.float32),
        "step_count": torch.tensor(99, dtype=torch.int64),
        "flag": torch.tensor(False, dtype=torch.bool),
    }
    avg_sd = _average_state_dicts([sd_1, sd_2])
    torch.testing.assert_close(avg_sd["w"], torch.tensor([4.0, 6.0], dtype=torch.float32))
    assert int(avg_sd["step_count"].item()) == 7
    assert bool(avg_sd["flag"].item()) is True

    # 2) End-to-end SWA k=2 run on synthetic panel loaders (allow_epoch0_checkpoint=False -> epochs 1 & 2 averaged)
    train_loader, val1_loader, val2_loader, test_loader = _make_synthetic_panel_loaders(seed=414)
    cfg_swa = _compose_cfg(["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m1_1_scalehead"].overrides])
    swa_run_id = "sprint412_swa2_smoke"
    swa_out = tmp_path / swa_run_id
    runs_dir = tmp_path / "runs"
    with open_dict(cfg_swa):
        cfg_swa.train.seed = 42
        cfg_swa.train.epochs = 2
        cfg_swa.train.swa_last_k = 2
        cfg_swa.train.batch_size = 4
        cfg_swa.train.num_workers = 0
        cfg_swa.train.device = "cpu"
        cfg_swa.train.mlflow.enabled = False
        cfg_swa.paths.output_dir = str(swa_out)
        cfg_swa.paths.checkpoint_dir = str(swa_out / "checkpoints")
        cfg_swa.paths.runs_dir = str(runs_dir)
        cfg_swa.experiment.run_id = swa_run_id

    swa_metrics = run_stage1_training(
        cfg_swa,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in swa_metrics.values())
    assert swa_metrics["swa_n_averaged"] == pytest.approx(2.0)
    swa_summary = load_run_summary(runs_dir / swa_run_id / "summary.json")
    assert swa_summary.status_label == "OK"
    assert swa_summary.metrics["swa_n_averaged"] == pytest.approx(2.0)

    # 3) Multimodal M3 LowRank L=60 Hawkes vs no_decay end-to-end synthetic cache run
    tickers = ["AAPL", "MSFT", "GOOGL"]
    data_root = tmp_path / "fnspid_m3_hawkes"
    _build_synthetic_multimodal_caches_with_timing(
        data_root, tickers=tickers, fold_id=1, ticker_set="dev"
    )

    for spec_key, expect_hawkes in (
        ("timexer_m3_lowrank_L60_hawkes", True),
        ("timexer_m3_lowrank_L60_no_decay", False),
    ):
        run_id = f"smoke_{spec_key}_fold1_s42"
        out_dir = tmp_path / "out" / spec_key
        cfg_m3 = _compose_cfg(["data=fnspid_stage1", *SPECS_BY_NAME[spec_key].overrides])
        with open_dict(cfg_m3):
            cfg_m3.data.root = str(data_root)
            cfg_m3.data.fold = 1
            cfg_m3.data.tickers.dev = tickers
            cfg_m3.data.text.enabled = True
            cfg_m3.data.text.indexed = True
            cfg_m3.data.text.layer_mode = "layer11"
            cfg_m3.train.ticker_set = "dev"
            cfg_m3.train.epochs = 2
            cfg_m3.train.swa_last_k = 2 if expect_hawkes else 0
            cfg_m3.train.recency_halflife_days = 30.0 if expect_hawkes else None
            cfg_m3.train.batch_size = 2
            cfg_m3.train.num_workers = 0
            cfg_m3.train.device = "cpu"
            cfg_m3.train.mlflow.enabled = False
            cfg_m3.train.max_train_windows = 4
            cfg_m3.train.max_val_windows = 4
            cfg_m3.train.max_test_windows = 4
            cfg_m3.paths.output_dir = str(out_dir)
            cfg_m3.paths.checkpoint_dir = str(out_dir / "checkpoints")
            cfg_m3.paths.runs_dir = str(runs_dir)
            cfg_m3.experiment.run_id = run_id

        m_check = build_model(cfg_m3)
        assert isinstance(m_check, TimeXerQR)
        assert m_check.mode == "M3"
        assert m_check.head_type == "lowrank_resmoe"
        assert isinstance(m_check.lowrank_head, LowRankResidualMoEHead)

        t_enc = build_text_encoder(cfg_m3)
        assert isinstance(t_enc, GatedAttentionMILTextEncoder)
        assert t_enc.use_temporal_decay is expect_hawkes

        tr_l, v1_l, v2_l, te_l = build_stage1_panel_loaders(cfg_m3)
        ds_tr = tr_l.dataset
        assert isinstance(ds_tr, SynchronizedPanelDataset)
        assert ds_tr.text_bag_store is not None
        assert float(ds_tr.text_bag_store.slot_age_hours.max().item()) == pytest.approx(6.5)
        assert float(ds_tr.text_bag_store.slot_is_offhours.max().item()) == pytest.approx(1.0)

        m3_metrics = run_stage1_training(
            cfg_m3,
            tr_l,
            v1_l,
            v2_l,
            te_l,
            device=torch.device("cpu"),
        )
        assert all(math.isfinite(v) for v in m3_metrics.values())
        assert m3_metrics["val1_crossing_rate"] == pytest.approx(0.0)
        assert m3_metrics["test_raw_crossing_rate"] == pytest.approx(0.0)

        summary_path = runs_dir / run_id / "summary.json"
        summary = load_run_summary(summary_path)
        raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary.status_label == "OK"
        assert raw_summary["nan_detected"] is False

        if expect_hawkes:
            assert "text_hawkes_alpha" in m3_metrics
            assert "text_hawkes_beta_offhours" in m3_metrics
            assert m3_metrics["text_hawkes_alpha"] > 0.0
            assert math.isfinite(m3_metrics["text_hawkes_beta_offhours"])
            assert "text_hawkes_alpha" in summary.metrics
            assert "text_hawkes_beta_offhours" in summary.metrics
            assert m3_metrics["swa_n_averaged"] == pytest.approx(2.0)
        else:
            assert "text_hawkes_alpha" not in m3_metrics
            assert "text_hawkes_beta_offhours" not in m3_metrics


def test_sprint412_paper_clean_consumer_wiring_end_to_end(tmp_path: Path) -> None:
    """Verify paper_clean consumer wiring in build_stage1_panel_loaders, run_stage1_matrix, and run_stage1_econometric."""
    # 1) Matrix job builder + CLI parsers accept ticker_set='paper_clean'
    jobs = build_stage1_matrix_jobs(
        suite="all",
        models=["timexer_m1_1_scalehead", "gjr_garch_frozen"],
        folds=[1],
        seeds=[42],
        ticker_set="paper_clean",
        data_root=tmp_path / "fnspid_clean",
        runs_dir=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    assert len(jobs) == 2
    by_runner = {j.runner: j for j in jobs}
    assert by_runner["neural"].run_id == "timexer_m1_1_scalehead_paper_clean_fold1_s42"
    assert "train.ticker_set=paper_clean" in by_runner["neural"].command
    assert by_runner["econometric"].run_id == "gjr_garch_frozen_paper_clean_fold1"
    assert "--ticker-set" in by_runner["econometric"].command
    ts_idx = by_runner["econometric"].command.index("--ticker-set")
    assert by_runner["econometric"].command[ts_idx + 1] == "paper_clean"

    matrix_args = matrix_mod.build_parser().parse_args(
        ["--ticker-set", "paper_clean", "--dry-run"]
    )
    assert matrix_args.ticker_set == "paper_clean"
    eco_args = eco_mod.build_parser().parse_args(
        ["--model", "gjr_garch", "--ticker-set", "paper_clean"]
    )
    assert eco_args.ticker_set == "paper_clean"

    # 2) build_stage1_panel_loaders + run_stage1_training with empty cfg.data.tickers.paper_clean
    clean_tickers = ["AAPL", "MSFT", "NVDA"]
    data_root = tmp_path / "fnspid_clean"
    _build_synthetic_multimodal_caches_with_timing(
        data_root, tickers=clean_tickers, fold_id=1, ticker_set="paper_clean"
    )
    manifest_path = data_root / "cache" / "paper_clean_universe.json"
    save_clean_universe_manifest(
        manifest_path,
        {
            "tickers": clean_tickers,
            "n_selected": len(clean_tickers),
            "n_candidates_scanned": len(clean_tickers),
            "n_passed_filters": len(clean_tickers),
            "target_size": 100,
            "min_valid_ratio": 0.98,
        },
    )

    cfg = _compose_cfg(
        ["data=fnspid_stage1", *SPECS_BY_NAME["timexer_m3_lowrank_L60_hawkes"].overrides]
    )
    assert list(cfg.data.tickers.paper_clean) == []
    run_id = "smoke_paper_clean_m3_hawkes_fold1_s42"
    out_dir = tmp_path / "out_paper_clean"
    runs_dir = tmp_path / "runs"
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.text.enabled = True
        cfg.data.text.indexed = True
        cfg.data.text.layer_mode = "layer11"
        cfg.train.ticker_set = "paper_clean"
        cfg.train.epochs = 1
        cfg.train.batch_size = 2
        cfg.train.num_workers = 0
        cfg.train.device = "cpu"
        cfg.train.mlflow.enabled = False
        cfg.train.max_train_windows = 2
        cfg.train.max_val_windows = 2
        cfg.train.max_test_windows = 2
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.checkpoint_dir = str(out_dir / "checkpoints")
        cfg.paths.runs_dir = str(runs_dir)
        cfg.experiment.run_id = run_id

    tr_l, v1_l, v2_l, te_l = build_stage1_panel_loaders(cfg)
    ds_tr = tr_l.dataset
    assert isinstance(ds_tr, SynchronizedPanelDataset)
    assert list(ds_tr.tickers) == clean_tickers

    metrics = run_stage1_training(
        cfg,
        tr_l,
        v1_l,
        v2_l,
        te_l,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["n_active_tickers"] == pytest.approx(float(len(clean_tickers)))

    # Mismatched manifest vs cached tickers must still raise ValueError
    save_clean_universe_manifest(
        manifest_path,
        {"tickers": ["AAPL", "MSFT"]},
    )
    with pytest.raises(ValueError, match="Cached tickers"):
        build_stage1_panel_loaders(cfg)

    # Absent manifest falls back cleanly to cached_tickers
    manifest_path.unlink()
    tr_fb, _, _, _ = build_stage1_panel_loaders(cfg)
    assert isinstance(tr_fb.dataset, SynchronizedPanelDataset)
    assert list(tr_fb.dataset.tickers) == clean_tickers
