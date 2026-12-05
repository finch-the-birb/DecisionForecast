"""Sprint 4.10 smoke tests for 3D sigma CQR plumbing, tail shift modes, and audit_cqr_modes CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from scripts.audit_cqr_modes import main as audit_cli_main
from scripts.compare_runs import load_run_summary
from scripts.run_stage1_oos_eval import main as oos_cli_main
from src.data.stage1_cache import save_stage1_panel_cache, stage1_panel_cache_path
from src.data.walk_forward import DEFAULT_FOLDS, stage1_walk_forward_splits
from src.evaluation.asymmetric_cqr_aci import (
    TailShiftMode,
    calibrate_panel_asymmetric_cqr_aci,
    calibrate_panel_static_split_cqr,
)
from src.evaluation.oos_pipeline import (
    FoldPredictions,
    audit_stitched_oos_model,
    run_oos_evaluation_and_emit_summary,
    stitch_calibrated_oos_folds,
)
from src.evaluation.stage1_scoring import evaluate_stage1_scores
from src.models.quantile_losses import STAGE1_QUANTILES

pytestmark = pytest.mark.smoke


def _reject_json_non_finite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")


def _make_3d_sigma_fold(
    fold_id: int,
    *,
    seed: int,
    t_val2: int = 75,
    t_test: int = 65,
    n_tickers: int = 3,
    n_horizons: int = 10,
    pred_scale_mult: float = 0.65,
    sigma_cal_jump: float = 1.0,
    sigma_test_jump: float = 2.6,
) -> FoldPredictions:
    """Create a fold where true conditional sigma_3d differs strongly from raw spread (qh - ql)."""
    rng = np.random.default_rng(seed + fold_id * 131)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)
    h_sqrt = np.sqrt(np.arange(1, n_horizons + 1, dtype=np.float64))

    # True conditional sigma varies across time, ticker, and horizon; raw spread is nearly flat/decoupled!
    ticker_mult = np.linspace(0.8, 1.4, n_tickers, dtype=np.float64)[None, :, None]
    t_profile_val = (1.0 + 0.35 * np.sin(np.linspace(0.0, 4.0, t_val2)))[:, None, None]
    t_profile_test = (1.0 + 0.50 * np.cos(np.linspace(0.0, 5.0, t_test)))[:, None, None]

    sigma_cal = (
        0.011 * sigma_cal_jump * t_profile_val * ticker_mult * h_sqrt[None, None, :]
    )  # [T_val2, N, H]
    sigma_test = (
        0.011 * sigma_test_jump * t_profile_test * ticker_mult * h_sqrt[None, None, :]
    )  # [T_test, N, H]

    y_val2 = rng.normal(0.0, 1.0, size=(t_val2, n_tickers, n_horizons)) * sigma_cal
    y_test = rng.normal(0.0, 1.0, size=(t_test, n_tickers, n_horizons)) * sigma_test

    # Raw model has sluggish constant-vol spread (does NOT track sigma_test_jump or t_profile_test!),
    # so "spread" scaling vs true 3D "sigma" scaling produce markedly different conformal widths.
    static_spread = 0.011 * pred_scale_mult * h_sqrt[None, None, :, None]
    q_val2 = np.sort(
        static_spread * z_taus[None, None, None, :]
        + rng.normal(0.0, 2e-4, size=(t_val2, n_tickers, n_horizons, taus.size)),
        axis=-1,
    )
    q_test = np.sort(
        static_spread * z_taus[None, None, None, :]
        + rng.normal(0.0, 2e-4, size=(t_test, n_tickers, n_horizons, taus.size)),
        axis=-1,
    )

    val2_valid = np.ones((t_val2, n_tickers), dtype=bool)
    test_valid = np.ones((t_test, n_tickers), dtype=bool)
    test_valid[3, n_tickers - 1] = False

    msg_vol = rng.uniform(0.2, 2.5, size=t_test)
    return FoldPredictions(
        fold_id=fold_id,
        val2_preds=q_val2,
        val2_targets=y_val2,
        val2_valid=val2_valid,
        test_preds=q_test,
        test_targets=y_test,
        test_valid=test_valid,
        msg_vol_test=msg_vol,
        sigma_test=sigma_test,
        sigma_cal=sigma_cal,
    )


def test_fold_predictions_3d_sigma_no_silent_spread_fallback_and_gw_instruments(
    tmp_path: Path,
) -> None:
    folds_ref = [_make_3d_sigma_fold(fid, seed=410) for fid in (1, 2, 3)]
    folds_comp = [
        _make_3d_sigma_fold(fid, seed=510, pred_scale_mult=0.45, sigma_test_jump=2.8)
        for fid in (1, 2, 3)
    ]

    # Also verify 2D [T, N] shape acceptance and bad-shape rejection on FoldPredictions.
    f0 = folds_ref[0]
    assert f0.sigma_cal is not None and f0.sigma_cal.ndim == 3
    assert f0.sigma_test is not None and f0.sigma_test.ndim == 3
    fold_2d = FoldPredictions(
        fold_id=1,
        val2_preds=f0.val2_preds,
        val2_targets=f0.val2_targets,
        val2_valid=f0.val2_valid,
        test_preds=f0.test_preds,
        test_targets=f0.test_targets,
        test_valid=f0.test_valid,
        sigma_test=f0.sigma_test[:, :, 0],
        sigma_cal=f0.sigma_cal[:, :, 0],
    )
    assert fold_2d.sigma_test is not None and fold_2d.sigma_test.ndim == 2
    with pytest.raises(ValueError, match="sigma_cal"):
        FoldPredictions(
            fold_id=1,
            val2_preds=f0.val2_preds,
            val2_targets=f0.val2_targets,
            val2_valid=f0.val2_valid,
            test_preds=f0.test_preds,
            test_targets=f0.test_targets,
            test_valid=f0.test_valid,
            sigma_cal=np.ones((4, 99)),
        )

    stitched_none = stitch_calibrated_oos_folds(
        folds_ref, window_size=50, score_scale_mode="none"
    )
    stitched_spread = stitch_calibrated_oos_folds(
        folds_ref, window_size=50, score_scale_mode="spread"
    )
    stitched_sigma = stitch_calibrated_oos_folds(
        folds_ref, window_size=50, score_scale_mode="sigma"
    )

    assert str(stitched_sigma["effective_score_scale_mode"].item()) == "sigma"
    assert bool(stitched_sigma["sigma_cal_present"].item()) is True
    assert not np.allclose(stitched_sigma["cal_preds"], stitched_spread["cal_preds"])
    assert not np.allclose(stitched_sigma["cal_preds"], stitched_none["cal_preds"])
    assert not np.allclose(stitched_sigma["lower_cal"], stitched_spread["lower_cal"])

    # Static split CQR also uses genuine sigma_cal + sigma_test without falling back to spread.
    split_spread = stitch_calibrated_oos_folds(
        folds_ref, calibration_mode="static_split_cqr", score_scale_mode="spread"
    )
    split_sigma = stitch_calibrated_oos_folds(
        folds_ref, calibration_mode="static_split_cqr", score_scale_mode="sigma"
    )
    assert str(split_sigma["effective_score_scale_mode"].item()) == "sigma"
    assert not np.allclose(split_sigma["cal_preds"], split_spread["cal_preds"])

    # Missing sigma_cal truthfully reports fallback to "spread" and sigma_cal_present == False.
    folds_missing_cal = [
        FoldPredictions(
            fold_id=f.fold_id,
            val2_preds=f.val2_preds,
            val2_targets=f.val2_targets,
            val2_valid=f.val2_valid,
            test_preds=f.test_preds,
            test_targets=f.test_targets,
            test_valid=f.test_valid,
            msg_vol_test=f.msg_vol_test,
            sigma_test=f.sigma_test,
            sigma_cal=None,
        )
        for f in folds_ref
    ]
    stitched_fallback = stitch_calibrated_oos_folds(
        folds_missing_cal, window_size=50, score_scale_mode="sigma"
    )
    assert str(stitched_fallback["effective_score_scale_mode"].item()) == "spread"
    assert bool(stitched_fallback["sigma_cal_present"].item()) is False
    np.testing.assert_allclose(stitched_fallback["cal_preds"], stitched_spread["cal_preds"])

    # 3D sigma_test reduces cleanly to 1D [T_oos] cross-sectional mean for GW instruments!
    t_oos = stitched_sigma["targets"].shape[0]
    assert stitched_sigma["sigma"].shape == (t_oos,)
    assert np.all(np.isfinite(stitched_sigma["sigma"]))

    stitched_comp_sigma = stitch_calibrated_oos_folds(
        folds_comp, window_size=50, score_scale_mode="sigma", tail_mode="proportional"
    )
    stitched_ref_prop = stitch_calibrated_oos_folds(
        folds_ref, window_size=50, score_scale_mode="sigma", tail_mode="proportional"
    )
    runs_dir = tmp_path / "runs"
    report, summary_path = run_oos_evaluation_and_emit_summary(
        "sprint410_sigma_oos",
        {"m_ref": stitched_ref_prop, "m_comp": stitched_comp_sigma},
        reference_model="m_ref",
        runs_dir=runs_dir,
        anchor_horizons=(1, 5, 10),
        mc_samples=40,
        n_boot=80,
        seed=7,
        tail_mode="proportional",
    )
    assert report["config"]["gw_has_instruments"] is True
    assert report["config"]["effective_score_scale_mode"] == "sigma"
    assert report["config"]["sigma_cal_present"] is True
    assert report["config"]["tail_mode"] == "proportional"
    assert report["pairwise"]["m_comp"]["h1"]["winkler"]["gw_df"] == pytest.approx(3.0)

    loaded_summary = load_run_summary(summary_path)
    assert loaded_summary.status_label == "OK"
    assert loaded_summary.metrics["gw_has_instruments"] is True
    assert loaded_summary.metrics["sigma_cal_present"] is True


@pytest.mark.parametrize("gamma", [0.0, 0.005])
@pytest.mark.parametrize("tail_mode_str", ["flat", "proportional", "endpoint_only"])
def test_tail_modes_and_gamma_preserve_monotonicity_and_patton_fz0_invariants(
    gamma: float,
    tail_mode_str: str,
) -> None:
    tail_mode = cast(TailShiftMode, tail_mode_str)
    # Scenario A: Under-dispersed Val-2 -> high-vol Test (widening eta_left > 0).
    folds_widen = [
        _make_3d_sigma_fold(
            fid,
            seed=700,
            t_val2=65,
            t_test=55,
            pred_scale_mult=0.55,
            sigma_cal_jump=1.0,
            sigma_test_jump=2.2,
        )
        for fid in (1, 2)
    ]
    # Scenario B: Over-dispersed high-vol Val-2 -> calm Test (tightening eta_left < 0).
    folds_tighten = [
        _make_3d_sigma_fold(
            fid,
            seed=800,
            t_val2=65,
            t_test=55,
            pred_scale_mult=2.5,
            sigma_cal_jump=2.5,
            sigma_test_jump=0.7,
        )
        for fid in (1, 2)
    ]

    for folds in (folds_widen, folds_tighten):
        stitched = stitch_calibrated_oos_folds(
            folds,
            gamma=gamma,
            window_size=45,
            score_scale_mode="sigma",
            tail_mode=tail_mode,
        )
        cal_preds = stitched["cal_preds"]
        lower_cal = stitched["lower_cal"]
        upper_cal = stitched["upper_cal"]
        es_cal = stitched["es_cal"]

        assert np.all(np.diff(cal_preds, axis=-1) >= 0.0)
        assert np.all(lower_cal <= upper_cal)
        assert np.all(lower_cal < 0.0)
        assert np.all(es_cal > 0.0)

        audit = audit_stitched_oos_model(
            stitched,
            quantiles=STAGE1_QUANTILES,
            alpha=0.10,
            anchor_horizons=(1, 5, 10),
            mc_samples=30,
            seed=3,
        )
        assert audit["cal_fz0"] < 0.0
        assert audit["cal_fz0_clipped_rate"] == 0.0
        for h in (1, 5, 10):
            assert audit[f"cal_fz0_h{h}"] < 0.0
            assert audit[f"cal_fz0_clipped_rate_h{h}"] == 0.0


def test_tail_modes_distinct_deep_tail_geometry() -> None:
    """Verify exact deep-tail geometry differences across flat, endpoint_only, and proportional."""
    f = _make_3d_sigma_fold(
        1,
        seed=909,
        t_val2=70,
        t_test=40,
        pred_scale_mult=0.50,
        sigma_cal_jump=1.0,
        sigma_test_jump=1.8,
    )
    idx_low = STAGE1_QUANTILES.index(0.05)
    idx_med = STAGE1_QUANTILES.index(0.50)

    res_default = calibrate_panel_static_split_cqr(
        f.val2_preds,
        f.val2_targets,
        f.test_preds,
        f.test_targets,
        score_scale_mode="sigma",
        scale_cal=f.sigma_cal,
        scale_test=f.sigma_test,
    )
    res_flat = calibrate_panel_static_split_cqr(
        f.val2_preds,
        f.val2_targets,
        f.test_preds,
        f.test_targets,
        score_scale_mode="sigma",
        scale_cal=f.sigma_cal,
        scale_test=f.sigma_test,
        tail_mode="flat",
    )
    res_prop = calibrate_panel_static_split_cqr(
        f.val2_preds,
        f.val2_targets,
        f.test_preds,
        f.test_targets,
        score_scale_mode="sigma",
        scale_cal=f.sigma_cal,
        scale_test=f.sigma_test,
        tail_mode="proportional",
    )
    res_end = calibrate_panel_static_split_cqr(
        f.val2_preds,
        f.val2_targets,
        f.test_preds,
        f.test_targets,
        score_scale_mode="sigma",
        scale_cal=f.sigma_cal,
        scale_test=f.sigma_test,
        tail_mode="endpoint_only",
    )

    assert res_default.quantiles_cal is not None
    assert res_flat.quantiles_cal is not None
    assert res_prop.quantiles_cal is not None
    assert res_end.quantiles_cal is not None

    # Default is bit-identical to tail_mode="flat".
    np.testing.assert_array_equal(res_default.quantiles_cal, res_flat.quantiles_cal)

    # All 3 tail modes calibrate the 90% interval endpoints [idx_low, idx_high] identically here,
    # and preserve the median 0.50, while producing distinct deep-tail spacing on [0.005..0.035]!
    np.testing.assert_allclose(res_flat.lower_cal, res_prop.lower_cal, atol=1e-12)
    np.testing.assert_allclose(res_flat.lower_cal, res_end.lower_cal, atol=1e-12)
    np.testing.assert_array_equal(
        res_prop.quantiles_cal[..., idx_med], f.test_preds[..., idx_med]
    )

    gap_raw = f.test_preds[..., idx_low] - f.test_preds[..., 0]
    gap_flat = res_flat.quantiles_cal[..., idx_low] - res_flat.quantiles_cal[..., 0]
    gap_prop = res_prop.quantiles_cal[..., idx_low] - res_prop.quantiles_cal[..., 0]
    np.testing.assert_allclose(gap_flat, gap_raw, atol=1e-12)
    # Under widening (eta_left > 0 -> ratio_left > 1), proportional widens deep left tail spacing!
    assert float(np.mean(gap_prop)) > float(np.mean(gap_flat)) * 1.15
    assert not np.allclose(res_prop.quantiles_cal[..., :idx_low], res_end.quantiles_cal[..., :idx_low])

    # Also check mild tightening (eta_left < 0): endpoint_only preserves outer raw quantiles < lower_target.
    f_tight = _make_3d_sigma_fold(
        1,
        seed=919,
        t_val2=70,
        t_test=30,
        pred_scale_mult=1.25,
        sigma_cal_jump=1.0,
        sigma_test_jump=1.0,
    )
    res_aci_end = calibrate_panel_asymmetric_cqr_aci(
        f_tight.val2_preds,
        f_tight.val2_targets,
        f_tight.test_preds,
        f_tight.test_targets,
        gamma=0.0,
        window_size=50,
        score_scale_mode="sigma",
        scale_cal=f_tight.sigma_cal,
        scale_test=f_tight.sigma_test,
        tail_mode="endpoint_only",
    )
    assert res_aci_end.quantiles_cal is not None
    scores_end = evaluate_stage1_scores(
        res_aci_end.quantiles_cal, f_tight.test_targets, quantiles=STAGE1_QUANTILES
    )
    assert scores_end["fz0"] < 0.0
    assert scores_end["fz0_clipped_rate"] == 0.0


def _build_synthetic_panel_cache_and_preds(
    tmp_path: Path,
    *,
    n_tickers: int = 2,
    horizon: int = 10,
    lookback: int = 20,
) -> tuple[Path, Path, dict[str, list[Path]]]:
    """Build compact multi-year synthetic FNSPID .npz caches + saved .pt prediction directories."""
    data_root = tmp_path / "FNSPID"
    outputs_root = tmp_path / "outputs" / "stage1_matrix"

    # Build ~55 trading dates per year across 2015..2023 (~495 dates total) so all 3 walk-forward
    # folds have non-empty Train/Val-1/Val-2/Test splits and GJR fitting runs in ~0.3s!
    b_days = pd.bdate_range("2015-01-02", "2023-12-29")
    calendar = b_days[::4]
    t_dates = len(calendar)
    rng = np.random.default_rng(202604)

    endo_panel = np.zeros((t_dates, n_tickers, 5), dtype=np.float32)
    # Time-varying heteroskedastic returns on channel 0.
    vol_regime = np.where(calendar.year >= 2022, 0.024, 0.011)[:, None]
    endo_panel[:, :, 0] = rng.normal(0.0, 1.0, size=(t_dates, n_tickers)).astype(np.float32) * vol_regime.astype(np.float32)
    exo_panel = rng.normal(0.0, 1.0, size=(t_dates, n_tickers, 4)).astype(np.float32)
    close_panel = 100.0 * np.exp(np.cumsum(endo_panel[:, :, 0].astype(np.float64), axis=0))
    is_tradable = np.ones((t_dates, n_tickers), dtype=bool)
    tickers = [f"T{k}" for k in range(n_tickers)]

    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_taus = stats.norm.ppf(taus)
    h_sqrt = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))

    model_fold_dirs: dict[str, list[Path]] = {
        "gjr_garch_frozen": [],
        "timexer_m1": [],
    }

    for fid in (1, 2, 3):
        cache_path = stage1_panel_cache_path(data_root, "paper", fid)
        save_stage1_panel_cache(
            cache_path,
            {
                "calendar": calendar,
                "tickers": tickers,
                "endo_panel": endo_panel,
                "exo_panel": exo_panel,
                "close_panel": close_panel,
                "is_tradable_panel": is_tradable,
            },
        )
        fw = stage1_walk_forward_splits(
            calendar,
            horizon=horizon,
            embargo=14,
            lookback=lookback,
            folds=(DEFAULT_FOLDS[fid - 1],),
        )[0]
        t_val2 = int(fw.val2_end_idx.size)
        t_test = int(fw.test_end_idx.size)

        y_val2 = rng.normal(0.0, 0.012, size=(t_val2, n_tickers, horizon)) * h_sqrt[None, None, :]
        y_test = rng.normal(0.0, 0.022, size=(t_test, n_tickers, horizon)) * h_sqrt[None, None, :]

        for model_name, mult, dir_suffix in (
            ("gjr_garch_frozen", 1.05, f"gjr_garch_frozen_paper_fold{fid}"),
            ("timexer_m1", 0.65, f"timexer_m1_paper_fold{fid}_s42"),
        ):
            fdir = outputs_root / dir_suffix
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / "config_resolved.yaml").write_text(
                f"data:\n  lookback_T: {lookback}\n  embargo_bars: 14\n",
                encoding="utf-8",
            )
            q_val2 = np.sort(
                0.012 * mult * h_sqrt[None, None, :, None] * z_taus[None, None, None, :]
                + rng.normal(0.0, 1e-4, size=(t_val2, n_tickers, horizon, taus.size)),
                axis=-1,
            )
            q_test = np.sort(
                0.012 * mult * h_sqrt[None, None, :, None] * z_taus[None, None, None, :]
                + rng.normal(0.0, 1e-4, size=(t_test, n_tickers, horizon, taus.size)),
                axis=-1,
            )
            # Deliberately store ONLY 1D sigma in test_predictions.pt and omit sigma in val2_predictions.pt
            # to prove --data-root reconstructs exact 3D [T, N, H] anchor_gjr_sigma!
            torch.save(
                {
                    "preds": torch.from_numpy(q_val2),
                    "targets": torch.from_numpy(y_val2),
                    "valid_mask": torch.ones((t_val2, n_tickers), dtype=torch.bool),
                },
                fdir / "val2_predictions.pt",
            )
            torch.save(
                {
                    "preds": torch.from_numpy(q_test),
                    "targets": torch.from_numpy(y_test),
                    "valid_mask": torch.ones((t_test, n_tickers), dtype=torch.bool),
                    "sigma": torch.full((t_test,), 0.015, dtype=torch.float64),
                },
                fdir / "test_predictions.pt",
            )
            model_fold_dirs[model_name].append(fdir)

    return data_root, outputs_root, model_fold_dirs


def test_oos_eval_and_audit_cqr_modes_cli_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root, outputs_root, model_fold_dirs = _build_synthetic_panel_cache_and_preds(tmp_path)

    # 1. Verify run_stage1_oos_eval.py CLI reconstructs 3D anchor_gjr_sigma and runs proportional tail_mode.
    runs_dir = tmp_path / "runs"
    spec_m1 = "timexer_m1=" + ",".join(str(p) for p in model_fold_dirs["timexer_m1"])
    spec_gjr = "gjr_garch_frozen=" + ",".join(str(p) for p in model_fold_dirs["gjr_garch_frozen"])

    rc_oos = oos_cli_main(
        [
            "--run-id",
            "cli_sigma_prop",
            "--model-spec",
            spec_m1,
            spec_gjr,
            "--reference-model",
            "timexer_m1",
            "--runs-dir",
            str(runs_dir),
            "--score-scale-mode",
            "sigma",
            "--tail-mode",
            "proportional",
            "--data-root",
            str(data_root),
            "--ticker-set",
            "paper",
            "--window-size",
            "20",
            "--mc-samples",
            "30",
            "--n-boot",
            "60",
        ]
    )
    assert rc_oos == 0
    oos_report = json.loads(
        (runs_dir / "cli_sigma_prop" / "oos_report.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )
    assert oos_report["config"]["effective_score_scale_mode"] == "sigma"
    assert oos_report["config"]["sigma_cal_present"] is True
    assert oos_report["config"]["tail_mode"] == "proportional"
    assert oos_report["config"]["gw_has_instruments"] is True
    assert oos_report["models"]["timexer_m1"]["cal_fz0"] < 0.0
    assert oos_report["models"]["timexer_m1"]["cal_fz0_clipped_rate"] == 0.0

    # 2. Verify scripts/audit_cqr_modes.py CLI end-to-end with --auto-discover, --data-root, and --output-json.
    capsys.readouterr()
    audit_json_path = tmp_path / "cqr_audit.json"
    rc_audit = audit_cli_main(
        [
            "--auto-discover",
            "--outputs-root",
            str(outputs_root),
            "--data-root",
            str(data_root),
            "--ticker-set",
            "paper",
            "--modes",
            "none,spread,sigma",
            "--gammas",
            "0.0,0.005",
            "--tail-modes",
            "flat,proportional,endpoint_only",
            "--window-size",
            "20",
            "--n-boot",
            "60",
            "--output-json",
            str(audit_json_path),
        ]
    )
    assert rc_audit == 0
    stdout = capsys.readouterr().out
    assert "### Stitched OOS CQR Audit Summary" in stdout
    assert "### Per-Fold OOS Breakdown (Fold 1, 2, 3)" in stdout
    for expected_token in (
        "coverage_h1",
        "cal_winkler_h1",
        "cal_winkler",
        "cal_crps",
        "cal_wql",
        "cal_fz0",
        "mcs_p_winkler_h1",
        "Fold 1",
        "Fold 2",
        "Fold 3",
        "gjr_garch_frozen",
        "timexer_m1",
    ):
        assert expected_token in stdout

    assert audit_json_path.is_file()
    payload = json.loads(
        audit_json_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_non_finite,
    )
    stitched_rows = payload["stitched_rows"]
    per_fold_rows = payload["per_fold_rows"]
    assert len(stitched_rows) == 2 * (1 + 3 * 2 * 3)  # 2 models * (raw + 18 CQR configs)
    assert len(per_fold_rows) == len(stitched_rows) * 3

    sigma_rows = [
        r
        for r in stitched_rows
        if r["model"] == "timexer_m1" and r["score_scale_mode"] == "sigma"
    ]
    spread_rows = [
        r
        for r in stitched_rows
        if r["model"] == "timexer_m1" and r["score_scale_mode"] == "spread"
    ]
    assert len(sigma_rows) == 6
    assert all(r["effective_score_scale_mode"] == "sigma" for r in sigma_rows)
    assert all(r["sigma_cal_present"] is True for r in sigma_rows)
    assert all(r["cal_fz0"] < 0.0 and r["cal_fz0_clipped_rate"] == 0.0 for r in sigma_rows)
    assert all(0.0 <= r["mcs_p_winkler_h1"] <= 1.0 for r in stitched_rows)

    # Confirm sigma mode actually differs from spread mode in the offline audit!
    sigma_flat_g0 = next(
        r for r in sigma_rows if r["gamma"] == 0.0 and r["tail_mode"] == "flat"
    )
    spread_flat_g0 = next(
        r for r in spread_rows if r["gamma"] == 0.0 and r["tail_mode"] == "flat"
    )
    assert sigma_flat_g0["cal_winkler_h1"] != spread_flat_g0["cal_winkler_h1"]
