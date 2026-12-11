"""Smoke and invariant tests for IndexedTextBagStore, Stage 1 ablations wiring, and run_stage1_matrix."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import scripts.run_stage1_matrix as matrix_mod
from scripts.compare_runs import load_run_summary
from scripts.run_stage1_matrix import (
    MODEL_ALIASES,
    SPECS_BY_NAME,
    STAGE1_MATRIX_SPECS,
    _resolve_selected_specs,
    build_stage1_matrix_jobs,
    is_run_completed,
    partition_resume_jobs,
)
from src.data.indexed_text_bags import IndexedTextBagStore
from src.data.panel_dataset import SynchronizedPanelDataset
from src.data.stage1_cache import (
    build_fold_text_bag_cache,
    build_stage1_panel_arrays,
    save_stage1_panel_cache,
    save_stage1_text_bag_cache,
    stage1_panel_cache_path,
    stage1_text_bag_cache_path,
)
from src.models.text_mil import GatedAttentionMILTextEncoder, NaiveMeanTextEncoder
from src.models.timexer_qr import TimeXerQR
from src.training.train import (
    build_model,
    build_stage1_loss,
    build_stage1_panel_loaders,
    build_text_encoder,
    make_panel_loader,
    run_stage1_training,
    train_stage1_epoch,
)

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _compose_cfg(overrides: list[str]) -> Any:
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides)


def _make_ohlcv_df(dates: pd.DatetimeIndex, *, seed: int, base_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    rets = rng.normal(0.0003, 0.015, size=n)
    close = base_price * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n))
    spread = np.abs(rng.normal(0.007, 0.003, size=n)) + 0.001
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * np.maximum(1.0 - spread, 0.5)
    volume = rng.integers(100_000, 1_500_000, size=n).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _build_synthetic_caches(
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
                    for idx in (120, 300, 560)
                ],
                "Lsa_summary": [f"{t} item {j}" for j in range(3)],
                "Article_title": [f"{t} title {j}" for j in range(3)],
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
    save_stage1_text_bag_cache(
        stage1_text_bag_cache_path(data_root, ticker_set, fold_id, layer_mode="layer11"),
        text_cache,
    )


@pytest.mark.parametrize("encoder_kind", ["gated_mil", "naive_mean"])
@pytest.mark.parametrize("layer_mode", ["layer11", "scalar_mix"])
@pytest.mark.parametrize("storage_dtype,atol", [("float32", 1e-5), ("float16", 1e-2)])
def test_indexed_text_bag_store_matches_dense_eval_parity(
    encoder_kind: Literal["gated_mil", "naive_mean"],
    layer_mode: Literal["layer11", "scalar_mix"],
    storage_dtype: Literal["float16", "float32"],
    atol: float,
) -> None:
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    n_dates, n_tickers, max_items, raw_dim = 28, 4, 3, 768
    lookback = 12
    tail = (raw_dim,) if layer_mode == "layer11" else (4, raw_dim)

    bag_embs = rng.normal(0.0, 0.3, size=(n_dates, n_tickers, max_items, *tail)).astype(np.float32)
    bag_mask = np.zeros((n_dates, n_tickers, max_items), dtype=bool)
    msg_count = np.zeros((n_dates, n_tickers), dtype=np.int64)

    # Sparse non-empty cells + padded invalid slots + empty days + truncated msg_count > max_items
    bag_mask[2, 0, :2] = True
    msg_count[2, 0] = 2
    bag_mask[5, 1, :3] = True
    msg_count[5, 1] = 5
    bag_mask[10, 2, :1] = True
    msg_count[10, 2] = 1
    bag_mask[14, 3, :2] = True
    msg_count[14, 3] = 2
    # Zero out non-active slots in source to make dense vs indexed unambiguous
    bag_embs[~bag_mask] = 999.0  # ensure masked padded entries never leak

    store = IndexedTextBagStore.from_dense_arrays(
        bag_embs, bag_mask, msg_count, storage_dtype=storage_dtype
    )
    assert store.n_slots == 4
    assert store.cell_to_slot.dtype == torch.int32
    assert int((store.cell_to_slot == -1).sum().item()) == n_dates * n_tickers - 4

    encoder: torch.nn.Module = (
        GatedAttentionMILTextEncoder(raw_dim=raw_dim, layer_mode=layer_mode)
        if encoder_kind == "gated_mil"
        else NaiveMeanTextEncoder(raw_dim=raw_dim, layer_mode=layer_mode)
    )
    encoder.eval()

    # Overlapping windows + window with all-empty news
    date_idx = torch.tensor([12, 16, 27], dtype=torch.int64)
    with torch.no_grad():
        indexed_out = store.encode_windows(date_idx, lookback, encoder, torch.device("cpu"))

        dense_embs = torch.stack(
            [
                torch.from_numpy(np.swapaxes(bag_embs[int(e) - lookback : int(e)], 0, 1))
                for e in date_idx
            ],
            dim=0,
        )
        dense_mask = torch.stack(
            [
                torch.from_numpy(np.swapaxes(bag_mask[int(e) - lookback : int(e)], 0, 1))
                for e in date_idx
            ],
            dim=0,
        )
        dense_msg = torch.stack(
            [
                torch.from_numpy(np.swapaxes(msg_count[int(e) - lookback : int(e)], 0, 1))
                for e in date_idx
            ],
            dim=0,
        )
        b_dates = date_idx.size(0)
        dense_out = encoder(
            dense_embs.reshape(b_dates * n_tickers, lookback, max_items, *tail),
            dense_mask.reshape(b_dates * n_tickers, lookback, max_items),
            dense_msg.reshape(b_dates * n_tickers, lookback),
        ).reshape(b_dates, n_tickers, lookback, -1)

    assert indexed_out.shape == (b_dates, n_tickers, lookback, 17)
    assert indexed_out.dtype == torch.float32
    assert torch.allclose(indexed_out, dense_out, atol=atol, rtol=0.0)
    # All-empty last window [15, 27) must be strictly zero
    assert torch.equal(indexed_out[2], torch.zeros_like(indexed_out[2]))

    # Empty date_idx edge case
    empty_out = store.encode_windows(
        torch.empty((0,), dtype=torch.int64), lookback, encoder, torch.device("cpu")
    )
    assert empty_out.shape == (0, n_tickers, lookback, 17)


@pytest.mark.parametrize("aggregation", ["gated_mil", "naive_mean"])
def test_indexed_loader_omits_bag_embs_and_preserves_text_encoder_gradients(
    aggregation: Literal["gated_mil", "naive_mean"],
) -> None:
    torch.manual_seed(23)
    rng = np.random.default_rng(23)
    n_dates, n_tickers, lookback, horizon = 120, 4, 96, 10
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"T{k}" for k in range(n_tickers)]
    rets = rng.normal(0.0003, 0.015, size=(n_dates, n_tickers)).astype(np.float64)
    close_panel = 100.0 * np.exp(np.cumsum(rets, axis=0))
    endo_panel = np.zeros((n_dates, n_tickers, 3), dtype=np.float32)
    endo_panel[..., 0] = rets.astype(np.float32)
    endo_panel[..., 1] = 0.01
    endo_panel[..., 2] = 0.01
    exo_panel = rng.normal(0.0, 0.5, size=(n_dates, n_tickers, 19)).astype(np.float32)
    is_tradable = np.ones((n_dates, n_tickers), dtype=bool)

    bag_embs = rng.normal(0.0, 0.25, size=(n_dates, n_tickers, 2, 768)).astype(np.float32)
    bag_mask = np.zeros((n_dates, n_tickers, 2), dtype=bool)
    msg_count = np.zeros((n_dates, n_tickers), dtype=np.int64)
    bag_mask[10:90:5, :, :2] = True
    msg_count[10:90:5, :] = 2

    store = IndexedTextBagStore.from_dense_arrays(
        bag_embs, bag_mask, msg_count, storage_dtype="float16"
    )
    ds = SynchronizedPanelDataset(
        calendar=dates,
        tickers=tickers,
        endo_panel=endo_panel,
        exo_panel=exo_panel,
        close_panel=close_panel,
        is_tradable_panel=is_tradable,
        sample_indices=np.array([96, 97], dtype=np.int64),
        lookback=lookback,
        horizon=horizon,
        text_bag_mode="indexed",
        text_bag_store=store,
    )
    loader = make_panel_loader(ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    assert "bag_embs" not in batch
    assert "bag_mask" not in batch
    assert "msg_count" not in batch
    assert batch["date_idx"].shape == (1,)

    cfg = _compose_cfg(
        ["data=fnspid_stage1", "model=timexer_qr", f"data.text.aggregation={aggregation}"]
    )
    model = build_model(cfg)
    text_encoder = build_text_encoder(cfg)
    if aggregation == "naive_mean":
        assert isinstance(text_encoder, NaiveMeanTextEncoder)
    else:
        assert isinstance(text_encoder, GatedAttentionMILTextEncoder)
    criterion = build_stage1_loss(cfg)

    params = list(model.parameters()) + list(text_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3)

    stats = train_stage1_epoch(
        model, text_encoder, loader, optimizer, criterion, torch.device("cpu")
    )
    assert all(math.isfinite(v) for v in stats.values())

    enc_grad_norms = [
        p.grad.detach().norm().item()
        for p in text_encoder.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(enc_grad_norms) == sum(1 for p in text_encoder.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in enc_grad_norms)
    assert sum(enc_grad_norms) > 0.0


def test_run_stage1_matrix_specs_compose_and_resume_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Exact matrix counts across suites
    eco_jobs = build_stage1_matrix_jobs(suite="econometric", ticker_set="paper")
    core_jobs = build_stage1_matrix_jobs(suite="core", ticker_set="paper")
    abl_jobs = build_stage1_matrix_jobs(suite="ablations", ticker_set="paper")
    all_jobs = build_stage1_matrix_jobs(suite="all", ticker_set="paper")

    assert len(eco_jobs) == 5 * 3
    assert len(core_jobs) == 8 * 3 * 5
    assert len(abl_jobs) == 121 * 3 * 5
    assert len(all_jobs) == len(eco_jobs) + len(core_jobs) + len(abl_jobs)

    for group_name, expected_ticker_set, expected_n_models in (
        ("s415_gateA_c100", "paper_clean", 12),
        ("s415_gateA_c300", "paper_clean_300", 12),
        ("s415_gateB_c100", "paper_clean", 16),
        ("s415_gateB_c300", "paper_clean_300", 16),
    ):
        g_jobs = build_stage1_matrix_jobs(group=group_name, folds=(1,), seeds=(42,))
        assert len(g_jobs) == expected_n_models
        assert all(j.ticker_set == expected_ticker_set for j in g_jobs)
    assert len({j.run_id for j in all_jobs}) == len(all_jobs)

    # 1a) Verify paper_clean_300 selects data=fnspid_stage1_clean300 for neural and passes --ticker-set paper_clean_300 for econometric
    c300_jobs = build_stage1_matrix_jobs(
        suite="all",
        models=["gjr_garch_frozen", "timexer_tslib_direct_L20", "patchtst_tslib_msgca_L20_t3"],
        folds=[1],
        seeds=[42],
        ticker_set="paper_clean_300",
        data_root=tmp_path / "fnspid",
        runs_dir=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    assert len(c300_jobs) == 3
    c300_by_spec = {j.spec_name: j for j in c300_jobs}
    assert "--ticker-set" in c300_by_spec["gjr_garch_frozen"].command
    ts_idx = c300_by_spec["gjr_garch_frozen"].command.index("--ticker-set")
    assert c300_by_spec["gjr_garch_frozen"].command[ts_idx + 1] == "paper_clean_300"
    for s_name in ("timexer_tslib_direct_L20", "patchtst_tslib_msgca_L20_t3"):
        cmd_s = c300_by_spec[s_name].command
        ov_s = cmd_s.index("data=fnspid_stage1_clean300")
        cfg_s = _compose_cfg(list(cmd_s[ov_s:]))
        assert int(cfg_s.data.clean_universe_size) == 300
        assert str(cfg_s.data.revin_vol_mode) == "ewma"
        assert bool(cfg_s.data.use_frozen_gjr_anchor) is False
        assert build_model(cfg_s) is not None

    # 1b) Verify Sprint 4.11 M1.1, Sprint 4.12 ScaleHead / Hawkes, and Sprint 4.13 Multi-Scale / Hawkes aliases
    assert MODEL_ALIASES["timexer_m1.1"] == "timexer_m1_1"
    assert MODEL_ALIASES["timexer_m1.1_har"] == "timexer_m1_1_har"
    assert MODEL_ALIASES["timexer_qr_m1_1"] == "timexer_m1_1"
    assert MODEL_ALIASES["timexer_m1.1_scalehead"] == "timexer_m1_1_scalehead"
    assert MODEL_ALIASES["timexer_m1.1_scalehead_har"] == "timexer_m1_1_scalehead_har"
    assert MODEL_ALIASES["timexer_m1_1_scalehead_L60"] == "timexer_m1_1_scalehead"
    assert MODEL_ALIASES["timexer_m3_hawkes"] == "timexer_m3_lowrank_L60_hawkes"
    assert MODEL_ALIASES["timexer_m3_no_decay"] == "timexer_m3_lowrank_L60_no_decay"
    assert MODEL_ALIASES["timexer_qr_lowrank_ms"] == "timexer_m1_lowrank_ms_no_har"
    assert MODEL_ALIASES["timexer_qr_m1_1_ms"] == "timexer_m1_1_scalehead_ms"
    assert MODEL_ALIASES["timexer_m1.1_scalehead_ms"] == "timexer_m1_1_scalehead_ms"
    assert MODEL_ALIASES["timexer_m1.1_scalehead_ms_har"] == "timexer_m1_1_scalehead_ms_har"
    assert MODEL_ALIASES["timexer_m3_L20_hawkes"] == "timexer_m3_lowrank_L20_hawkes"
    assert MODEL_ALIASES["timexer_m3_ms_hawkes"] == "timexer_m3_lowrank_ms_hawkes"
    resolved_m1_1 = _resolve_selected_specs("ablations", ["timexer_m1.1", "timexer_m1.1_har", "timexer_qr_m1_1"])
    assert [spec.name for spec in resolved_m1_1] == ["timexer_m1_1", "timexer_m1_1_har"]
    resolved_s412 = _resolve_selected_specs(
        "ablations",
        [
            "timexer_m1.1_scalehead",
            "timexer_m1_1_scalehead_L60",
            "timexer_m1.1_scalehead_har",
            "timexer_m3_hawkes",
            "timexer_m3_no_decay",
        ],
    )
    assert [spec.name for spec in resolved_s412] == [
        "timexer_m1_1_scalehead",
        "timexer_m1_1_scalehead_har",
        "timexer_m3_lowrank_L60_hawkes",
        "timexer_m3_lowrank_L60_no_decay",
    ]
    resolved_s413 = _resolve_selected_specs(
        "ablations",
        [
            "timexer_qr_lowrank_ms",
            "timexer_qr_m1_1_ms",
            "timexer_m1.1_scalehead_ms",
            "timexer_m1.1_scalehead_ms_har",
            "timexer_m3_L20_hawkes",
            "timexer_m3_ms_hawkes",
        ],
    )
    assert [spec.name for spec in resolved_s413] == [
        "timexer_m1_lowrank_ms_no_har",
        "timexer_m1_1_scalehead_ms",
        "timexer_m1_1_scalehead_ms_har",
        "timexer_m3_lowrank_L20_hawkes",
        "timexer_m3_lowrank_ms_hawkes",
    ]

    assert SPECS_BY_NAME["timexer_m1_1"].overrides == (
        "model=timexer_qr_m1_1",
        "model.mode=M1",
        "data.lookback_T=60",
        "data.patch_len=10",
        "data.patch_stride=5",
        "model.patch_len=10",
        "model.patch_stride=5",
        "train.val_metric=crps_norm",
        "train.calibration.score_scale_mode=sigma",
        "train.calibration.tail_mode=proportional",
    )
    assert SPECS_BY_NAME["timexer_m1_1_har"].overrides == (
        "model=timexer_qr_m1_1",
        "model.mode=M1",
        "data.lookback_T=60",
        "data.patch_len=10",
        "data.patch_stride=5",
        "model.patch_len=10",
        "model.patch_stride=5",
        "model.use_har_features=true",
        "train.val_metric=crps_norm",
        "train.calibration.score_scale_mode=sigma",
        "train.calibration.tail_mode=proportional",
    )

    # 2) Verify every unique neural spec in STAGE1_MATRIX_SPECS composes cleanly in Hydra
    seen_model_cfgs: set[tuple[Any, ...]] = set()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        for spec in STAGE1_MATRIX_SPECS:
            if spec.runner != "neural":
                continue
            one_job = build_stage1_matrix_jobs(
                suite=spec.suite,
                models=[spec.name],
                folds=[1],
                seeds=[42],
                ticker_set="dev",
                data_root=tmp_path / "fnspid",
                runs_dir=tmp_path / "runs",
                outputs_root=tmp_path / "outputs",
            )[0]
            # Extract Hydra overrides starting at 'data=fnspid_stage1'
            ov_idx = one_job.command.index("data=fnspid_stage1")
            overrides = list(one_job.command[ov_idx:])
            cfg = compose(config_name="config", overrides=overrides)
            model_sig = (
                int(cfg.data.lookback_T),
                int(cfg.data.patch_len),
                int(cfg.data.patch_stride),
                str(cfg.model),
            )
            if "_s415_" in spec.name or "_s416_" in spec.name:
                # train.py build_model / build_stage1_loss wiring for *_s415_* / *_s416_* lands in parallel Wave 2 task t3
                continue
            if model_sig not in seen_model_cfgs:
                seen_model_cfgs.add(model_sig)
                model = build_model(cfg)
                assert model is not None
            _ = build_text_encoder(cfg)
            _ = build_stage1_loss(cfg)

    # 3) Resume safety across ok / failed / oom / nan / corrupt / missing summaries
    runs_dir = tmp_path / "runs"
    outputs_root = tmp_path / "outputs"
    selected_models = ["timexer_m2", "timexer_t1", "qr_ridge", "gjr_garch"]
    jobs = build_stage1_matrix_jobs(
        suite="all",
        models=selected_models,
        folds=[1],
        seeds=[42, 123],
        ticker_set="dev",
        data_root=tmp_path / "fnspid",
        runs_dir=runs_dir,
        outputs_root=outputs_root,
    )
    # 2 neural * 2 seeds + 2 eco * 1 = 6 jobs
    assert len(jobs) == 6
    by_id = {j.run_id: j for j in jobs}

    def _write_summary(run_id: str, payload: Any) -> None:
        p = by_id[run_id].summary_path
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, str):
            p.write_text(payload, encoding="utf-8")
        else:
            p.write_text(json.dumps(payload), encoding="utf-8")

    current_sha = matrix_mod.get_git_sha()
    _write_summary(
        "timexer_m2_dev_fold1_s42",
        {"run_id": "timexer_m2_dev_fold1_s42", "git_sha": current_sha, "status": "ok", "nan_detected": False, "metrics": {"val1_wql": 0.1}},
    )
    _write_summary(
        "timexer_m2_dev_fold1_s123",
        {"run_id": "timexer_m2_dev_fold1_s123", "git_sha": current_sha, "status": "failed", "nan_detected": False, "metrics": {}},
    )
    _write_summary(
        "timexer_t1_dev_fold1_s42",
        {"run_id": "timexer_t1_dev_fold1_s42", "git_sha": current_sha, "status": "oom", "nan_detected": False, "metrics": {}},
    )
    _write_summary(
        "timexer_t1_dev_fold1_s123",
        {"run_id": "timexer_t1_dev_fold1_s123", "git_sha": current_sha, "status": "ok", "nan_detected": True, "metrics": {"val1_wql": None}},
    )
    _write_summary("qr_ridge_dev_fold1", "{corrupt json")
    # gjr_garch_dev_fold1 intentionally missing

    assert is_run_completed(by_id["timexer_m2_dev_fold1_s42"].summary_path) is True
    for retry_id in (
        "timexer_m2_dev_fold1_s123",
        "timexer_t1_dev_fold1_s42",
        "timexer_t1_dev_fold1_s123",
        "qr_ridge_dev_fold1",
        "gjr_garch_dev_fold1",
    ):
        assert is_run_completed(by_id[retry_id].summary_path) is False

    pending, skipped = partition_resume_jobs(jobs)
    assert [j.run_id for j in skipped] == ["timexer_m2_dev_fold1_s42"]
    assert len(pending) == 5

    # Dry-run must NOT call subprocess.run
    executed_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        executed_cmds.append(list(cmd))
        # Determine run_id from command and write status='ok' summary
        if "--run-id" in cmd:
            rid = cmd[cmd.index("--run-id") + 1]
        else:
            rid = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("+experiment.run_id="))
        _write_summary(
            rid,
            {"run_id": rid, "git_sha": current_sha, "status": "ok", "nan_detected": False, "metrics": {"val1_wql": 0.1}},
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(matrix_mod.subprocess, "run", _fake_subprocess_run)

    rc_dry = matrix_mod.main(
        [
            "--suite",
            "all",
            "--models",
            ",".join(selected_models),
            "--folds",
            "1",
            "--seeds",
            "42,123",
            "--ticker-set",
            "dev",
            "--data-root",
            str(tmp_path / "fnspid"),
            "--runs-dir",
            str(runs_dir),
            "--outputs-root",
            str(outputs_root),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert executed_cmds == []

    # Execute mode runs only the 5 pending jobs
    rc_exec = matrix_mod.main(
        [
            "--suite",
            "all",
            "--models",
            ",".join(selected_models),
            "--folds",
            "1",
            "--seeds",
            "42,123",
            "--ticker-set",
            "dev",
            "--data-root",
            str(tmp_path / "fnspid"),
            "--runs-dir",
            str(runs_dir),
            "--outputs-root",
            str(outputs_root),
            "--execute",
        ]
    )
    assert rc_exec == 0
    assert len(executed_cmds) == 5

    # Second execute pass skips all 6 completed runs
    executed_cmds.clear()
    rc_exec2 = matrix_mod.main(
        [
            "--suite",
            "all",
            "--models",
            ",".join(selected_models),
            "--folds",
            "1",
            "--seeds",
            "42,123",
            "--ticker-set",
            "dev",
            "--data-root",
            str(tmp_path / "fnspid"),
            "--runs-dir",
            str(runs_dir),
            "--outputs-root",
            str(outputs_root),
            "--execute",
        ]
    )
    assert rc_exec2 == 0
    assert executed_cmds == []


@pytest.fixture(scope="module")
def _shared_ablation_data_root(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA"]
    data_root = tmp_path_factory.mktemp("fnspid_shared")
    _build_synthetic_caches(data_root, tickers=tickers, fold_id=1, ticker_set="dev")
    return data_root, tickers


@pytest.mark.parametrize(
    ("ablation_tag", "extra_overrides", "expected_mode", "expected_decoding", "expected_cal_mode"),
    [
        ("M2", ["model=timexer_qr_m2"], "M2", "direct", "asymmetric_cqr_aci"),
        ("T1", ["model=timexer_qr", "data.text.aggregation=naive_mean"], "M3", "direct", "asymmetric_cqr_aci"),
        ("N1", ["model=timexer_qr", "+model.monotonicity_mode=softplus", "model.loss.lambda_cross=0.0"], "M3", "direct", "asymmetric_cqr_aci"),
        ("N2", ["model=timexer_qr", "+model.monotonicity_mode=pava"], "M3", "direct", "asymmetric_cqr_aci"),
        ("D1", ["model=timexer_qr_d1"], "M3", "recursive", "asymmetric_cqr_aci"),
        ("C1", ["model=timexer_qr", "+train.calibration.mode=static_split_cqr"], "M3", "direct", "static_split_cqr"),
    ],
)
def test_stage1_ablations_end_to_end_run_stage1_training_smoke(
    ablation_tag: str,
    extra_overrides: list[str],
    expected_mode: str,
    expected_decoding: str,
    expected_cal_mode: str,
    tmp_path: Path,
    _shared_ablation_data_root: tuple[Path, list[str]],
) -> None:
    torch.manual_seed(42)
    data_root, tickers = _shared_ablation_data_root

    run_id = f"smoke_{ablation_tag.lower()}_fold1_s42"
    out_dir = tmp_path / "out" / ablation_tag
    runs_dir = tmp_path / "runs"

    cfg = _compose_cfg(["data=fnspid_stage1", *extra_overrides])
    with open_dict(cfg):
        cfg.data.root = str(data_root)
        cfg.data.fold = 1
        cfg.data.tickers.dev = tickers
        cfg.data.text.enabled = True
        cfg.data.text.layer_mode = "layer11"
        cfg.train.ticker_set = "dev"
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

    model = build_model(cfg)
    assert isinstance(model, TimeXerQR)
    assert model.mode == expected_mode
    assert model.decoding_mode == expected_decoding

    text_encoder = build_text_encoder(cfg)
    if ablation_tag == "T1":
        assert isinstance(text_encoder, NaiveMeanTextEncoder)
    else:
        assert isinstance(text_encoder, GatedAttentionMILTextEncoder)

    train_loader, val1_loader, val2_loader, test_loader = build_stage1_panel_loaders(cfg)
    first_batch = next(iter(train_loader))
    assert "bag_embs" not in first_batch
    assert first_batch["date_idx"].shape == (2,)

    combined = run_stage1_training(
        cfg,
        train_loader,
        val1_loader,
        val2_loader,
        test_loader,
        device=torch.device("cpu"),
    )
    assert all(math.isfinite(v) for v in combined.values())
    if ablation_tag == "N1":
        assert model.monotonicity_mode == "softplus"
        assert combined["val1_crossing_rate"] == pytest.approx(0.0)
        assert combined["test_raw_crossing_rate"] == pytest.approx(0.0)
    if ablation_tag == "N2":
        assert model.monotonicity_mode == "pava"
        assert combined["val1_crossing_rate"] == pytest.approx(0.0)
        assert combined["test_raw_crossing_rate"] == pytest.approx(0.0)
    if ablation_tag == "C1":
        assert combined["aci_gamma"] == pytest.approx(0.0)

    metrics_json = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["calibration_mode"] == expected_cal_mode

    loaded = load_run_summary(runs_dir / run_id / "summary.json")
    assert loaded.status_label == "OK"
    assert (out_dir / "val2_predictions.pt").is_file()
    assert (out_dir / "test_predictions.pt").is_file()
    assert (out_dir / "calibrated_predictions.pt").is_file()
