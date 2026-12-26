"""Contract suite 18: v2.4 OOS pipeline, seam-free Basel proxy, N=299 CLI, and qualitative figures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

from scripts import run_stage1_oos_eval as oos_cli
from src.data.stage1_cache import save_stage1_panel_cache
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation import econometric_tests as et
from src.evaluation import oos_pipeline as op
from src.evaluation.asymmetric_cqr_aci import compute_shared_ewma_calibration_scale
from src.models.quantile_losses import STAGE1_QUANTILES

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/home/finch/dev/DecisionForecast")


def _load_vak_figs_module() -> Any:
    cand_local = REPO_ROOT / "paper" / "scripts" / "generate_vak_qualitative_figs.py"
    cand_main = MAIN_REPO_ROOT / "paper" / "scripts" / "generate_vak_qualitative_figs.py"
    path = cand_local if cand_local.is_file() else cand_main
    if not path.is_file():
        pytest.skip(f"generate_vak_qualitative_figs.py not found at {cand_local} or {cand_main}")
    spec = importlib.util.spec_from_file_location("generate_vak_qualitative_figs", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_panel_cache(n_tickers: int = 3, seed: int = 7) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2015-01-02", "2023-12-29")
    t_len = len(cal)
    rets = rng.normal(0.0, 0.015, size=(t_len, n_tickers)).astype(np.float32)
    endo = np.zeros((t_len, n_tickers, 3), dtype=np.float32)
    endo[:, :, 0] = rets
    endo[:, :, 1] = 0.01
    endo[:, :, 2] = 0.02
    exo = rng.normal(0.0, 0.1, size=(t_len, n_tickers, 19)).astype(np.float32)
    close = np.full((t_len, n_tickers), 100.0, dtype=np.float32)
    trad = np.ones((t_len, n_tickers), dtype=bool)
    return cal, endo, exo, close, trad


def test_calendar_end_idx_recovers_nine_val2_scores_at_test0() -> None:
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)
    t_v2, t_te, n_a, n_h = 30, 15, 2, 10
    # 4-stage walk-forward gap for h=10, embargo=14 -> Val-2 ends at te_o - 24
    cal_end_idx = np.arange(100, 100 + t_v2, dtype=np.int64)
    test_end_idx = np.arange(100 + t_v2 + 23, 100 + t_v2 + 23 + t_te, dtype=np.int64)

    qv = 0.01 * z_q[None, None, None, :] * np.ones((t_v2, n_a, n_h, 1))
    qt = 0.01 * z_q[None, None, None, :] * np.ones((t_te, n_a, n_h, 1))
    yv = np.zeros((t_v2, n_a, n_h), dtype=np.float64)
    # Inject large negative shocks strictly into the last 9 Val-2 rows (matured before Test[0]!)
    yv[-9:, :, 9] = -0.25
    yt = np.zeros((t_te, n_a, n_h), dtype=np.float64)
    mv = np.ones((t_v2, n_a), dtype=bool)
    mt = np.ones((t_te, n_a), dtype=bool)

    fold_no_cal = op.FoldPredictions(1, qv, yv, mv, qt, yt, mt)
    fold_with_cal = op.FoldPredictions(1, qv, yv, mv, qt, yt, mt, cal_end_idx=cal_end_idx, test_end_idx=test_end_idx)

    st_no = op.stitch_calibrated_oos_folds([fold_no_cal], gamma=0.0, window_size=30, tail_mode="flat")
    st_cal = op.stitch_calibrated_oos_folds([fold_with_cal], gamma=0.0, window_size=30, tail_mode="flat")

    # Without calendar indices, Test[0] h=10 withholds the last 9 Val-2 scores -> eta_left == 0
    assert float(st_no["eta_left"][0, 0, 9]) < 0.05
    # With calendar indices, all 9 matured Val-2 shock scores enter Test[0] h=10 -> large positive eta_left
    assert float(st_cal["eta_left"][0, 0, 9]) > 0.15
    assert st_cal["fold_boundaries"].tolist() == [0, t_te]

    with pytest.raises(ValueError, match="both be provided or both be None"):
        op.FoldPredictions(1, qv, yv, mv, qt, yt, mt, cal_end_idx=cal_end_idx)
    with pytest.raises(ValueError, match="Expected cal_end_idx"):
        op.FoldPredictions(1, qv, yv, mv, qt, yt, mt, cal_end_idx=cal_end_idx[:-1], test_end_idx=test_end_idx)


def test_basel_h1_stats_max_neg_v1_and_seam_free_windows() -> None:
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    i1 = int(np.argmin(np.abs(taus - 0.01)))
    # Positive q_0.01 must contribute 0.0 capital (not abs(v1))
    t_len, n_a = 60, 2
    q_pos = np.full((t_len, n_a, len(taus)), 0.02, dtype=np.float64)
    y_pos = np.full((t_len, n_a), 0.05, dtype=np.float64)
    vm = np.ones((t_len, n_a), dtype=bool)
    stats_pos = op._basel_h1_stats(q_pos, y_pos, vm, taus, alpha=0.10, window=40)
    assert stats_pos["mean_implied_capital_var"] == pytest.approx(0.0)

    # Seam-free rolling windows: 2 folds of 60 days each, window=40 -> 2 * (60-40+1) = 42 per ticker
    q_h1 = np.full((120, 2, len(taus)), -0.02, dtype=np.float64)
    q_h1[:, :, i1] = -0.03
    y_h1 = np.zeros((120, 2), dtype=np.float64)
    # Place 5 breaches at end of fold 1 (55..59) and 5 breaches at start of fold 2 (60..64)
    y_h1[55:65, :] = -0.05
    vm_2 = np.ones((120, 2), dtype=bool)

    with_seams = op._basel_h1_stats(q_h1, y_h1, vm_2, taus, alpha=0.10, window=40, fold_boundaries=[0, 60, 120])
    no_seams = op._basel_h1_stats(q_h1, y_h1, vm_2, taus, alpha=0.10, window=40, fold_boundaries=None)

    assert with_seams["n_asset_windows"] == pytest.approx(2.0 * (2 * (60 - 40 + 1)))
    assert no_seams["n_asset_windows"] == pytest.approx(2.0 * (120 - 40 + 1))
    # With seams, no window sees all 10 breaches -> red zone == 0
    assert with_seams["red_zone_share"] == pytest.approx(0.0)
    # Without seams, crossing windows see all 10 breaches -> red zone > 0
    assert no_seams["red_zone_share"] > 0.0

    # Verify compute_basel_traffic_light_audit automatically derives fold_boundaries from fold_ids
    q4 = np.broadcast_to(q_h1[:, :, None, :], (120, 2, 10, len(taus))).copy()
    y3 = np.broadcast_to(y_h1[:, :, None], (120, 2, 10)).copy()
    st = {
        "raw_preds": q4, "cal_preds": q4, "targets": y3, "valid_mask": vm_2,
        "fold_ids": np.concatenate([np.ones(60, dtype=np.int64), np.full(60, 2, dtype=np.int64)]),
    }
    btl = op.compute_basel_traffic_light_audit({"m": st}, window=40)["m"]
    assert btl["n_asset_windows"] == pytest.approx(2.0 * 42.0)
    assert btl["red_zone_share"] == pytest.approx(0.0)


def test_fold_boundaries_and_combination_mode_wiring() -> None:
    rng = np.random.default_rng(2026)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)

    def _folds(mult: float) -> list[op.FoldPredictions]:
        out: list[op.FoldPredictions] = []
        for fid, t_te in ((1, 30), (2, 28), (3, 26)):
            r = np.random.default_rng(100 + fid)
            qv = (mult * 0.015) * z_q[None, None, None, :] * np.ones((20, 3, 10, 1))
            qt = (mult * 0.015) * z_q[None, None, None, :] * np.ones((t_te, 3, 10, 1))
            yv = r.normal(0.0, 0.015, size=(20, 3, 10))
            yt = r.normal(0.0, 0.015, size=(t_te, 3, 10))
            out.append(op.FoldPredictions(fid, qv, yv, np.ones((20, 3), dtype=bool), qt, yt, np.ones((t_te, 3), dtype=bool)))
        return out

    st_a = op.stitch_calibrated_oos_folds(_folds(1.0), gamma=0.0, window_size=20, pool_shrink_lambda=0.5, tail_mode="left_tail_smooth")
    st_b = op.stitch_calibrated_oos_folds(_folds(1.5), gamma=0.0, window_size=20, pool_shrink_lambda=0.5, tail_mode="left_tail_smooth")
    assert st_a["fold_boundaries"].tolist() == [0, 30, 58, 84]

    rep_hommel = op.compare_stitched_oos_models(
        {"a": st_a, "b": st_b}, reference_model="a", mc_samples=40, n_boot=40, seed=5,
        combination_mode="hommel", excluded_tickers=["BSV"],
    )
    rep_simes = op.compare_stitched_oos_models(
        {"a": st_a, "b": st_b}, reference_model="a", mc_samples=40, n_boot=40, seed=5,
        combination_mode="simes",
    )
    rep_hmp = op.compare_stitched_oos_models(
        {"a": st_a, "b": st_b}, reference_model="a", mc_samples=40, n_boot=40, seed=5,
        combination_mode="hmp",
    )
    cfg = rep_hommel["config"]
    assert cfg["fold_boundaries"] == [0, 30, 58, 84]
    assert cfg["gamma"] == pytest.approx(0.0)
    assert cfg["window_size"] == 20
    assert cfg["calibration_mode"] == "asymmetric_cqr_aci"
    assert cfg["pool_shrink_lambda"] == pytest.approx(0.5)
    assert cfg["tail_mode"] == "left_tail_smooth"
    assert cfg["combination_mode"] == "hommel"
    assert cfg["excluded_tickers"] == ["BSV"]
    assert rep_simes["config"]["combination_mode"] == "simes"
    assert rep_hmp["config"]["combination_mode"] == "hmp"

    # Confirm seam-aware DM matches direct call with fold_boundaries=[0, 30, 58, 84]
    ca = op._loss_cubes(st_a["cal_preds"], st_a["targets"], st_a["valid_mask"], st_a["lower_cal"], st_a["upper_cal"], st_a["es_cal"], taus, 0.10)
    cb = op._loss_cubes(st_b["cal_preds"], st_b["targets"], st_b["valid_mask"], st_b["lower_cal"], st_b["upper_cal"], st_b["es_cal"], taus, 0.10)
    dm_direct = et.panel_diebold_mariano(cb["crps"][:, :, 9], ca["crps"][:, :, 9], horizon=10, fold_boundaries=[0, 30, 58, 84])
    assert rep_hommel["pairwise"]["b"]["h10"]["crps"]["dm_statistic"] == pytest.approx(dm_direct["statistic"])
    assert rep_hommel["pairwise"]["b"]["h10"]["crps"]["dm_hac_se"] == pytest.approx(dm_direct["hac_se"])
    # MCS uses automatic PPW block length floored at max(2*h, 15) -> >= 20 for h=10
    assert rep_hommel["mcs"]["h10"]["crps"]["block_len"] >= 20

    # Invalid combination_mode raises ValueError
    with pytest.raises(ValueError, match="combination_mode"):
        op.audit_stitched_oos_model(st_a, combination_mode="invalid")  # type: ignore[arg-type]
    _ = rng


def test_cli_exclude_tickers_panel_override_combination_mode_and_export_losses(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    tickers_full = ["AAPL", "BSV", "MSFT"]
    cal, endo, exo, close, trad = _make_panel_cache(n_tickers=3, seed=42)
    ewma_all = compute_shared_ewma_calibration_scale(endo[:, :, 0].astype(np.float64), horizon=10)
    custom_cache_dir = tmp_path / "ood_caches"
    custom_cache_dir.mkdir(parents=True)

    for fid in (1, 2, 3):
        p_path = custom_cache_dir / f"custom_panel_fold{fid}.npz"
        save_stage1_panel_cache(
            p_path,
            {"calendar": cal, "tickers": np.array(tickers_full), "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad},
        )
        fw = stage1_walk_forward_splits(cal, horizon=10, lookback=60, folds=(DEFAULT_FOLDS[fid - 1],))[0]
        t_v2, t_te = 20, 22
        yv = rng.normal(0.0, 0.015, size=(t_v2, 3, 10))
        yt = rng.normal(0.0, 0.015, size=(t_te, 3, 10))
        vv = np.ones((t_v2, 3), dtype=bool)
        vt = np.ones((t_te, 3), dtype=bool)
        sc_v = ewma_all[fw.val2_end_idx[:t_v2] - 1]
        sc_t = ewma_all[fw.test_end_idx[:t_te] - 1]

        for m_name, mult in (("ref", 1.0), ("alt", 1.3)):
            qv = (mult * 0.015) * z_q[None, None, None, :] + np.zeros((t_v2, 3, 10, 1))
            qt = (mult * 0.015) * z_q[None, None, None, :] + np.zeros((t_te, 3, 10, 1))
            fdir = tmp_path / "bundles" / m_name / f"fold{fid}"
            fdir.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": torch.from_numpy(qv), "targets": torch.from_numpy(yv), "valid_mask": torch.from_numpy(vv), "sigma_panel": torch.from_numpy(sc_v)}, fdir / "val2_predictions.pt")
            torch.save({"preds": torch.from_numpy(qt), "targets": torch.from_numpy(yt), "valid_mask": torch.from_numpy(vt), "sigma_panel": torch.from_numpy(sc_t)}, fdir / "test_predictions.pt")
            # Pre-sliced 2-ticker ground-truth bundles (AAPL, MSFT)
            keep = np.array([True, False, True])
            fdir2 = tmp_path / "bundles_n2" / m_name / f"fold{fid}"
            fdir2.mkdir(parents=True, exist_ok=True)
            torch.save({"preds": torch.from_numpy(qv[:, keep]), "targets": torch.from_numpy(yv[:, keep]), "valid_mask": torch.from_numpy(vv[:, keep]), "sigma_panel": torch.from_numpy(sc_v[:, keep]), "end_idx": torch.from_numpy(fw.val2_end_idx[:t_v2])}, fdir2 / "val2_predictions.pt")
            torch.save({"preds": torch.from_numpy(qt[:, keep]), "targets": torch.from_numpy(yt[:, keep]), "valid_mask": torch.from_numpy(vt[:, keep]), "sigma_panel": torch.from_numpy(sc_t[:, keep]), "end_idx": torch.from_numpy(fw.test_end_idx[:t_te])}, fdir2 / "test_predictions.pt")

    loss_npz = tmp_path / "out" / "oos_losses.npz"
    rc = oos_cli.main([
        "--run-id", "v24_excl_cli",
        "--model-spec",
        "ref=" + ",".join(str(tmp_path / "bundles" / "ref" / f"fold{f}") for f in (1, 2, 3)),
        "alt=" + ",".join(str(tmp_path / "bundles" / "alt" / f"fold{f}") for f in (1, 2, 3)),
        "--reference-model", "ref",
        "--runs-dir", str(tmp_path / "runs"),
        "--panel-cache-dir", str(custom_cache_dir),
        "--panel-cache-pattern", "custom_panel_fold{fold_id}.npz",
        "--unified-cal-scale", "ewma_shared",
        "--pool-shrink-lambda", "0.75",
        "--tail-mode", "left_tail_smooth",
        "--gamma", "0.0",
        "--window-size", "250",
        "--exclude-tickers", "BSV",
        "--combination-mode", "simes",
        "--export-oos-losses-npz", str(loss_npz),
        "--mc-samples", "30",
        "--n-boot", "30",
    ])
    assert rc == 0
    rep = json.loads((tmp_path / "runs" / "v24_excl_cli" / "oos_report.json").read_text(encoding="utf-8"))
    assert rep["models"]["ref"]["n_tickers"] == 2.0
    assert rep["config"]["excluded_tickers"] == ["BSV"]
    assert rep["config"]["combination_mode"] == "simes"
    assert rep["config"]["gamma"] == pytest.approx(0.0)
    assert rep["config"]["window_size"] == 250
    assert rep["config"]["calibration_mode"] == "asymmetric_cqr_aci"
    assert rep["config"]["pool_shrink_lambda"] == pytest.approx(0.75)
    assert rep["config"]["tail_mode"] == "left_tail_smooth"
    assert rep["config"]["fold_boundaries"] == [0, 22, 44, 66]

    # Exact parity against pre-sliced 2-ticker run
    rc2 = oos_cli.main([
        "--run-id", "v24_n2_parity",
        "--model-spec",
        "ref=" + ",".join(str(tmp_path / "bundles_n2" / "ref" / f"fold{f}") for f in (1, 2, 3)),
        "alt=" + ",".join(str(tmp_path / "bundles_n2" / "alt" / f"fold{f}") for f in (1, 2, 3)),
        "--reference-model", "ref",
        "--runs-dir", str(tmp_path / "runs"),
        "--pool-shrink-lambda", "0.75",
        "--score-scale-mode", "sigma",
        "--tail-mode", "left_tail_smooth",
        "--gamma", "0.0",
        "--window-size", "250",
        "--combination-mode", "simes",
        "--mc-samples", "30",
        "--n-boot", "30",
    ])
    assert rc2 == 0
    rep2 = json.loads((tmp_path / "runs" / "v24_n2_parity" / "oos_report.json").read_text(encoding="utf-8"))
    assert rep["models"]["ref"]["cal_crps"] == pytest.approx(rep2["models"]["ref"]["cal_crps"], abs=1e-12)
    assert rep["models"]["ref"]["cal_fz0"] == pytest.approx(rep2["models"]["ref"]["cal_fz0"], abs=1e-12)

    # Check exported NPZ schema compatibility with scripts/export_dataset_stats.py
    assert loss_npz.is_file()
    with np.load(loss_npz, allow_pickle=False) as lnpz:
        assert lnpz["oos_losses"].shape == (66, 2)
        assert lnpz["crps_losses"].shape == (66, 2, 10)
        assert lnpz["fz0_losses"].shape == (66, 2, 10)
        assert lnpz["valid_mask"].shape == (66, 2)
        assert lnpz["tickers"].tolist() == ["AAPL", "MSFT"]
        assert lnpz["ticker_order"].tolist() == ["AAPL", "MSFT"]
        assert lnpz["fold_boundaries"].tolist() == [0, 22, 44, 66]

    # Excluding tickers without any ticker metadata must fail cleanly (rc == 1)
    rc_fail = oos_cli.main([
        "--run-id", "v24_excl_fail",
        "--model-spec", "ref=" + ",".join(str(tmp_path / "bundles" / "ref" / f"fold{f}") for f in (1, 2, 3)),
        "--runs-dir", str(tmp_path / "runs"),
        "--exclude-tickers", "BSV",
    ])
    assert rc_fail == 1


def test_vak_qualitative_figs_gjr_recal_fallback_exclude_and_gamma_sweep(tmp_path: Path) -> None:
    figs_mod = _load_vak_figs_module()
    rng = np.random.default_rng(77)
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    t_v2, t_te, n_t, n_h = 20, 18, 4, 10
    tickers = ["NVDA", "TSLA", "BABA", "BSV"]
    dates = np.array([f"2022-05-{i + 1:02d}" for i in range(t_te)], dtype=str)
    yt = rng.normal(0.0, 0.02, size=(t_te, n_t, n_h))
    yv = rng.normal(0.0, 0.02, size=(t_v2, n_t, n_h))
    sig_v = np.full((t_v2, n_t, n_h), 0.02, dtype=np.float64)
    sig_t = np.full((t_te, n_t, n_h), 0.02, dtype=np.float64)
    vm = np.ones((t_te, n_t), dtype=bool)
    vv = np.ones((t_v2, n_t), dtype=bool)

    def _save_bundle(d: Path, mult: float) -> None:
        d.mkdir(parents=True, exist_ok=True)
        qv = (mult * 0.02) * z_q[None, None, None, :] + np.zeros((t_v2, n_t, n_h, 1))
        qt = (mult * 0.02) * z_q[None, None, None, :] + np.zeros((t_te, n_t, n_h, 1))
        torch.save({"preds": torch.from_numpy(qv), "targets": torch.from_numpy(yv), "valid_mask": torch.from_numpy(vv), "sigma_panel": torch.from_numpy(sig_v), "tickers": tickers}, d / "val2_predictions.pt")
        torch.save({"preds": torch.from_numpy(qt), "targets": torch.from_numpy(yt), "valid_mask": torch.from_numpy(vm), "sigma_panel": torch.from_numpy(sig_t), "tickers": tickers}, d / "test_predictions.pt")

    d_patch = tmp_path / "patch_f2"
    d_mix = tmp_path / "mix_f2"
    d_gjr = tmp_path / "gjr_f2"
    _save_bundle(d_patch, 1.0)
    _save_bundle(d_mix, 1.1)
    _save_bundle(d_gjr, 1.5)

    # Legacy bells NPZ with intentionally distinct gjr_garch curves
    legacy_gjr = np.zeros((t_te, 3, n_h, len(STAGE1_QUANTILES)), dtype=np.float64)
    bells_npz = tmp_path / "bells_fold2_s42.npz"
    np.savez(
        bells_npz,
        dates=dates,
        tickers=np.array(["NVDA", "TSLA", "BABA"]),
        model_names=np.array(["gjr_garch", "patchtst", "timemixer"]),
        cal_preds=np.stack([legacy_gjr, legacy_gjr, legacy_gjr], axis=0),
        raw_preds=np.stack([legacy_gjr, legacy_gjr, legacy_gjr], axis=0),
        targets=yt[:, :3, :],
        valid_mask=vm[:, :3],
        revin_sigma=np.full((t_te, 3), 0.02),
        news_count=np.ones((t_te, 3), dtype=np.int32),
        day_has_news=np.ones((t_te, 3), dtype=bool),
    )

    # (a) With --gjr-fold2-dir: recalibrates gjr_garch .pt predictions instead of legacy NPZ zeros
    out_recal = tmp_path / "figs_recal"
    assert figs_mod.main([
        "--out-dir", str(out_recal),
        "--bells-npz", str(bells_npz),
        "--patchtst-fold2-dir", str(d_patch),
        "--timemixer-fold2-dir", str(d_mix),
        "--gjr-fold2-dir", str(d_gjr),
        "--exclude-tickers", "BSV",
        "--gamma-sweep", "0.0,0.005",
    ]) == 0
    for suffix in ("_g0", "_g0.005"):
        assert (out_recal / f"fig_stage1_fans_10d{suffix}.png").is_file()
        assert (out_recal / f"fig_stage1_densities{suffix}.png").is_file()

    data_recal = figs_mod.load_and_recalibrate_fold2(
        bells_npz=bells_npz,
        model_dirs=[("patchtst_msgca", "PatchTST + MSGCA", d_patch), ("timemixer_msgca", "TimeMixer + MSGCA", d_mix)],
        gjr_fold2_dir=d_gjr,
        gamma=0.0,
        pool_shrink_lambda=0.75,
        exclude_tickers=["BSV"],
    )
    assert data_recal["gjr_recalibrated"] is True
    assert data_recal["excluded_tickers"] == ["BSV"]
    assert float(np.max(np.abs(data_recal["cal_by_model"]["gjr_garch"]))) > 1e-3

    # (b) Without --gjr-fold2-dir (or missing dir): graceful fallback to legacy bells NPZ
    data_fb = figs_mod.load_and_recalibrate_fold2(
        bells_npz=bells_npz,
        model_dirs=[("patchtst_msgca", "PatchTST + MSGCA", d_patch), ("timemixer_msgca", "TimeMixer + MSGCA", d_mix)],
        gjr_fold2_dir=tmp_path / "nonexistent_gjr",
        gamma=0.0,
        pool_shrink_lambda=0.75,
        exclude_tickers=["BSV"],
    )
    assert data_fb["gjr_recalibrated"] is False
    assert np.allclose(data_fb["cal_by_model"]["gjr_garch"], 0.0)


def test_vak_qualitative_figs_ewma_shared_precedence_over_bundle_sigma(tmp_path: Path) -> None:
    """When data_root is supplied, ewma_shared must override bundle sigma_panel (audit-batch2 #31)."""
    figs_mod = _load_vak_figs_module()
    rng = np.random.default_rng(123)
    z_q = stats.norm.ppf(np.asarray(STAGE1_QUANTILES, dtype=np.float64))
    cal, endo, exo, close, trad = _make_panel_cache(n_tickers=3, seed=123)
    tickers = ["NVDA", "TSLA", "BABA"]
    data_root = tmp_path / "data"
    cache_path = data_root / "stage1_panel_paper_clean_300_fold2.npz"
    save_stage1_panel_cache(
        cache_path,
        {"calendar": cal, "tickers": np.array(tickers), "endo_panel": endo, "exo_panel": exo, "close_panel": close, "is_tradable_panel": trad},
    )
    fw = stage1_walk_forward_splits(cal, horizon=10, lookback=60, folds=(DEFAULT_FOLDS[1],))[0]
    t_v2, t_te = int(fw.val2_end_idx.size), int(fw.test_end_idx.size)
    # Build a decoy bundle sigma_panel that is dramatically different (100x larger) from real EWMA scale
    decoy_sig_v = np.full((t_v2, 3, 10), 2.0, dtype=np.float64)
    decoy_sig_t = np.full((t_te, 3, 10), 2.0, dtype=np.float64)
    yv = rng.normal(0.0, 0.015, size=(t_v2, 3, 10))
    yt = rng.normal(0.0, 0.015, size=(t_te, 3, 10))
    qv = 0.015 * z_q[None, None, None, :] + np.zeros((t_v2, 3, 10, 1))
    qt = 0.015 * z_q[None, None, None, :] + np.zeros((t_te, 3, 10, 1))
    vv = np.ones((t_v2, 3), dtype=bool)
    vt = np.ones((t_te, 3), dtype=bool)
    # Introduce a sharp volatility shift in Test so ewma_shared vs constant decoy produce distinct calibrated quantiles
    decoy_sig_t[t_te // 2 :, :, :] = 0.001

    fdir = tmp_path / "patch_f2"
    fdir.mkdir(parents=True, exist_ok=True)
    torch.save({"preds": torch.from_numpy(qv), "targets": torch.from_numpy(yv), "valid_mask": torch.from_numpy(vv), "sigma_panel": torch.from_numpy(decoy_sig_v), "tickers": tickers}, fdir / "val2_predictions.pt")
    torch.save({"preds": torch.from_numpy(qt), "targets": torch.from_numpy(yt), "valid_mask": torch.from_numpy(vt), "sigma_panel": torch.from_numpy(decoy_sig_t), "tickers": tickers}, fdir / "test_predictions.pt")

    ewma_full = compute_shared_ewma_calibration_scale(endo[:, :, 0].astype(np.float64), horizon=10)
    expected_shared = (ewma_full[fw.val2_end_idx - 1], ewma_full[fw.test_end_idx - 1])

    st_with_root, shared_out = figs_mod._recalibrate_fold2_bundle(
        fdir, gamma=0.0, pool_shrink_lambda=0.75, exclude_set=set(),
        data_root=data_root, ticker_set="paper_clean_300",
        shared_scale_ref=None, anchor_cache={},
    )
    assert shared_out is not None
    assert np.allclose(shared_out[0], expected_shared[0], atol=1e-12)
    assert np.allclose(shared_out[1], expected_shared[1], atol=1e-12)
    # Confirm calibrated output differs from using the decoy bundle sigma_panel
    st_decoy, shared_decoy = figs_mod._recalibrate_fold2_bundle(
        fdir, gamma=0.0, pool_shrink_lambda=0.75, exclude_set=set(),
        data_root=None, ticker_set="paper_clean_300",
        shared_scale_ref=None, anchor_cache={},
    )
    assert shared_decoy is not None and np.allclose(shared_decoy[0], decoy_sig_v)
    assert float(np.max(np.abs(st_with_root["cal_preds"] - st_decoy["cal_preds"]))) > 1e-4
