"""Contract suite 24: v2.4.1 B2 probit PDF, B3 Z2/DQ floors, B7-Stage1 guards/FZG/CRPS-CW, B8 manifest, and RunPod --status/--stop."""

from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path
from typing import Any, Self
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats  # type: ignore[import-untyped]

from scripts import build_ood_53c1_manifest as ood_manifest
from scripts import pod_sync_ssh
from src.evaluation import asymmetric_cqr_aci as cqr
from src.evaluation import econometric_tests as et
from src.evaluation import oos_pipeline as op
from src.evaluation import stage1_scoring as sc
from src.models.quantile_losses import STAGE1_QUANTILES

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_OOD_DIR = Path("/home/finch/dev/DecisionForecast/artifacts/runs/ood_53c1")


def _load_vak_figs_module() -> Any:
    path = REPO_ROOT / "paper" / "scripts" / "generate_vak_qualitative_figs.py"
    spec = importlib.util.spec_from_file_location("generate_vak_qualitative_figs_t24", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _count_interior_peaks(pdf: np.ndarray, tol: float = 1e-12) -> int:
    """Count strict interior local maxima of a sampled 1D density."""
    peaks = 0
    for i in range(1, pdf.size - 1):
        if pdf[i] > pdf[i - 1] + tol and pdf[i] > pdf[i + 1] + tol:
            peaks += 1
    return peaks


# --- B2: Probit-coordinate monotone PDF reconstruction ---


@pytest.mark.parametrize("dist_name,dist", [("normal", stats.norm()), ("student_t_6", stats.t(df=6.0))])
def test_b2_probit_pdf_is_strictly_unimodal(dist_name: str, dist: Any) -> None:
    figs_mod = _load_vak_figs_module()
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    assert taus.size == 15
    q_vals = dist.ppf(taus)

    y_grid, pdf = figs_mod.reconstruct_monotone_pdf(taus, q_vals, n_grid=320)
    assert y_grid.shape == (320,) and pdf.shape == (320,)
    assert np.all(np.isfinite(y_grid)) and np.all(np.isfinite(pdf))
    assert np.all(np.diff(y_grid) > 0.0)
    assert np.all(pdf > 0.0)

    n_peaks = _count_interior_peaks(pdf)
    assert n_peaks == 1, f"{dist_name}: expected 1 interior peak (no M-dip), got {n_peaks}"
    peak_y = float(y_grid[int(np.argmax(pdf))])
    assert abs(peak_y) < 0.05, f"{dist_name}: peak at y={peak_y:.4f} far from 0"

    if dist_name == "normal":
        # Probit interpolation reproduces exact N(0, 1) density.
        np.testing.assert_allclose(pdf, stats.norm.pdf(y_grid), rtol=1e-4, atol=1e-5)
    else:
        # Smooth approximation to Student-t(6) density with no dip at y=0.
        true_pdf = dist.pdf(y_grid)
        assert float(np.max(np.abs(pdf - true_pdf))) < 0.005


def test_b2_probit_pdf_monotone_fallback_on_step_curve() -> None:
    figs_mod = _load_vak_figs_module()
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    # Sharp empirical step where cubic spline overshoots -> falls back to probit PCHIP.
    q_step = np.where(taus < 0.5, -0.05, 0.05)
    y_grid, pdf = figs_mod.reconstruct_monotone_pdf(taus, q_step, n_grid=320)
    assert np.all(np.isfinite(y_grid)) and np.all(np.isfinite(pdf))
    assert np.all(np.diff(y_grid) > 0.0)
    assert np.all(pdf > 0.0)


# --- B3: Default mc_samples=2500 & non-overlapping stride-h Z2 ---


def test_b3_default_mc_samples_2500_removes_h10_hommel_floor() -> None:
    import inspect

    assert inspect.signature(et.non_overlapping_hmp_test).parameters["n_mc"].default == 2500
    assert inspect.signature(op.audit_stitched_oos_model).parameters["mc_samples"].default == 2500
    assert inspect.signature(op.compute_per_fold_oos_breakdown).parameters["mc_samples"].default == 2500
    assert inspect.signature(op.compare_stitched_oos_models).parameters["mc_samples"].default == 2500
    assert inspect.signature(op.run_oos_evaluation_and_emit_summary).parameters["mc_samples"].default == 2500

    # H_10 * 10 / (n_mc + 1): > 0.05 at n_mc=500, < 0.05 at n_mc=2500
    h10 = float(np.sum(1.0 / np.arange(1, 11, dtype=np.float64)))
    assert h10 * (10.0 / 501.0) > 0.05
    assert h10 * (10.0 / 2501.0) < 0.05


def test_b3_acerbi_szekely_z2_nonoverlapping_size_power_and_boundaries() -> None:
    rng = np.random.default_rng(2026)
    sigma, beta = 0.02, 0.05
    n_obs = 1500
    y = rng.normal(0.0, sigma, size=n_obs)
    var_q = np.full(n_obs, sigma * float(stats.norm.ppf(beta)))
    es_true = np.full(n_obs, sigma * float(stats.norm.pdf(stats.norm.ppf(beta)) / beta))

    for h in (5, 10):
        res_ok = et.acerbi_szekely_z2_nonoverlapping(
            y, var_q, es_true, beta=beta, horizon=h, n_boot=600,
            seed=11, combination_mode="hommel", fold_boundaries=[0, 500, 1000, 1500],
        )
        assert res_ok["horizon"] == h
        assert res_ok["n_subsamples"] == h
        assert res_ok["combination_mode"] == "hommel"
        assert len(res_ok["offset_statistics"]) == h
        assert res_ok["statistic"] == pytest.approx(float(np.mean(res_ok["offset_statistics"])))
        assert 0.0 <= res_ok["p_value"] <= 1.0
        assert 0.0 <= res_ok["z2_boot_pvalue"] <= 1.0
        assert res_ok["z2_boot_pvalue"] > 0.05
        assert res_ok["median_boot_pvalue"] > 0.05

        res_bad = et.acerbi_szekely_z2_nonoverlapping(
            y, var_q, 0.30 * es_true, beta=beta, horizon=h, n_boot=600,
            seed=11, combination_mode="hommel",
        )
        res_bad_simes = et.acerbi_szekely_z2_nonoverlapping(
            y, var_q, 0.30 * es_true, beta=beta, horizon=h, n_boot=600,
            seed=11, combination_mode="simes",
        )
        assert res_bad["statistic"] < -1.0
        assert res_bad["median_p_value"] < 0.05
        assert res_bad["median_boot_pvalue"] < 0.05
        assert res_bad_simes["p_value"] < 0.05
        assert res_bad_simes["z2_boot_pvalue"] < 0.05
        assert res_bad["p_value"] >= res_bad_simes["p_value"] - 1e-12
        if h == 5:
            assert res_bad["p_value"] < 0.05
            assert res_bad["z2_boot_pvalue"] < 0.05

    with pytest.raises(ValueError, match="horizon"):
        et.acerbi_szekely_z2_nonoverlapping(y, var_q, es_true, horizon=0)
    with pytest.raises(ValueError, match="combination_mode"):
        et.acerbi_szekely_z2_nonoverlapping(y, var_q, es_true, horizon=5, combination_mode="bad")  # type: ignore[arg-type]


def test_b3_and_b7_oos_pipeline_keys_fzg_and_pareto_tail() -> None:
    rng = np.random.default_rng(99)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_t = stats.t.ppf(taus, df=5.0)
    t_oos, n_k, n_h = 90, 2, 10
    preds = (0.015 * z_t)[None, None, None, :] + np.zeros((t_oos, n_k, n_h, 1))
    # Inject a slight positive-shifted slice to confirm real-line FZG stays finite alongside FZ0
    targets = 0.015 * rng.standard_t(df=5.0, size=(t_oos, n_k, n_h))
    vm = np.ones((t_oos, n_k), dtype=bool)
    fids = np.repeat(np.array([1, 2, 3], dtype=np.int64), 30)
    stitched = {
        "raw_preds": preds,
        "cal_preds": preds * 1.05,
        "targets": targets,
        "valid_mask": vm,
        "fold_ids": fids,
        "fold_boundaries": np.array([0, 30, 60, 90], dtype=np.int64),
    }

    audit = op.audit_stitched_oos_model(
        stitched, quantiles=STAGE1_QUANTILES, alpha=0.10, anchor_horizons=(1, 5, 10),
        mc_samples=120, seed=3, pareto_tail=True,
    )
    # B3 per-horizon DQ, Z2, and non-overlapping Z2 keys + legacy compatibility
    for h in (1, 5, 10):
        assert f"left_dq_oos_pass_rate_h{h}" in audit
        assert audit[f"dq_left_pass_h{h}"] == pytest.approx(audit[f"left_dq_oos_pass_rate_h{h}"])
        assert f"left_z2_boot_pass_rate_h{h}" in audit
        assert f"left_z2_mean_h{h}" in audit
    for h in (5, 10):
        assert f"left_z2_nonoverlap_boot_pass_rate_h{h}" in audit
        assert f"left_z2_nonoverlap_mean_h{h}" in audit
        assert f"left_z2_nonoverlap_pass_rate_h{h}" in audit
    assert "left_z2_nonoverlap_boot_pass_rate" in audit
    assert "left_z2_nonoverlap_mean" in audit
    assert "left_dq_oos_pass_rate" in audit and "left_z2_mean" in audit

    # B7 FZG real-line ES/VaR keys
    assert math.isfinite(audit["raw_fzg"]) and math.isfinite(audit["cal_fzg"])
    for h in (1, 5, 10):
        assert math.isfinite(audit[f"raw_fzg_h{h}"]) and math.isfinite(audit[f"cal_fzg_h{h}"])

    # B7 Pareto tail secondary diagnostics exercised & distinct on Student-t(5)
    assert audit["pareto_tail_enabled"] == 1.0
    assert math.isfinite(audit["cal_es_pareto"]) and math.isfinite(audit["cal_fz0_pareto"])
    assert math.isfinite(audit["cal_es"]) and math.isfinite(audit["cal_fz0"])
    assert audit["cal_es_pareto"] > audit["cal_es"]
    assert audit["raw_es_pareto"] > audit["raw_es"]
    assert audit["cal_fz0_pareto"] != pytest.approx(audit["cal_fz0"])

    # _loss_cubes exposes fzg matching patton_fzg_loss
    low_i = int(np.argmin(np.abs(taus - 0.05)))
    hi_i = int(np.argmin(np.abs(taus - 0.95)))
    es_cal = sc.trapezoidal_es(stitched["cal_preds"], STAGE1_QUANTILES, beta=0.05)
    cubes = op._loss_cubes(
        stitched["cal_preds"], targets, vm,
        stitched["cal_preds"][..., low_i], stitched["cal_preds"][..., hi_i], es_cal, taus, 0.10,
    )
    assert "fzg" in cubes and cubes["fzg"].shape == targets.shape
    assert float(np.mean(cubes["fzg"])) == pytest.approx(audit["cal_fzg"])

    # compare_stitched_oos_models records pareto_tail flag in config
    rep = op.compare_stitched_oos_models(
        {"m1": stitched, "m2": stitched}, reference_model="m1",
        mc_samples=40, n_boot=40, seed=1, pareto_tail=True,
    )
    assert rep["config"]["pareto_tail"] is True


# --- B7-Stage1: Extreme negative-eta median guard & CRPS Bregman Clark-West ---


@pytest.mark.parametrize("tail_mode", ("flat", "endpoint_only", "left_tail_smooth", "proportional"))
def test_b7_extreme_negative_eta_clamped_around_median(tail_mode: str) -> None:
    taus = STAGE1_QUANTILES
    idx_low, med_idx, idx_high = 5, 9, 12  # 0.05, 0.50, 0.95
    q_raw = np.array(
        [-0.10, -0.09, -0.08, -0.07, -0.06, -0.05, -0.04, -0.03, -0.01, 0.00, 0.01, 0.03, 0.05, 0.07, 0.09],
        dtype=np.float64,
    )[None, :]
    # Extreme negative eta would push lower_t = +0.45 > q_med=0 and upper_t = -0.45 < q_med=0 without guard
    eta_l = np.array([-0.50], dtype=np.float64)
    eta_r = np.array([-0.50], dtype=np.float64)
    shifted = cqr._apply_tail_calibration_shifts(
        q_raw, taus, idx_low, idx_high, eta_l, eta_r, alpha=0.10, tail_mode=tail_mode,  # type: ignore[arg-type]
    )
    q_med = float(q_raw[0, med_idx])
    assert float(shifted[0, idx_low]) <= q_med - 1e-6 + 1e-15
    assert float(shifted[0, idx_high]) >= q_med + 1e-6 - 1e-15
    assert float(shifted[0, med_idx]) == pytest.approx(q_med)
    # Entire quantile vector must remain non-decreasing (no inversion!)
    assert float(np.min(np.diff(shifted[0]))) >= -1e-12

    # Direct _guard_and_bound_point check with q_med_r
    rl, ru, eff_el, is_inv, _ = cqr._guard_and_bound_point(
        -0.05, 0.05, -0.50, -0.50, 0.08, tail_mode=tail_mode, q_med_r=0.0, eps=1e-6,  # type: ignore[arg-type]
    )
    assert is_inv is True
    assert rl <= -1e-6 + 1e-15
    assert ru >= 1e-6 - 1e-15
    assert rl < ru
    assert eff_el == pytest.approx(-0.05 - rl)


def test_b7_panel_bregman_clark_west_loss_type_and_exact_crps_divergence() -> None:
    # Exact hand-checked step CDF divergence for Q=2, tau=[0.25, 0.75] -> w=[0.5, 0.5]
    # F_a puts 0.5 at 0, 0.5 at 2; F_b puts 0.5 at 1, 0.5 at 3 -> int (F_a - F_b)^2 dz = 0.5
    qa = np.array([[0.0, 2.0], [1.0, 2.0]], dtype=np.float64)
    qb = np.array([[1.0, 3.0], [1.0, 2.0]], dtype=np.float64)
    div = et._crps_quantile_bregman_divergence(qa, qb, quantiles=[0.25, 0.75])
    np.testing.assert_allclose(div, np.array([0.5, 0.0]), atol=1e-12)

    # Verify against dense numerical Riemann integration for STAGE1_QUANTILES
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    rng = np.random.default_rng(12)
    qa15 = np.sort(rng.normal(0.0, 1.0, size=(3, 4, len(taus))), axis=-1)
    qb15 = np.sort(rng.normal(0.2, 1.2, size=(3, 4, len(taus))), axis=-1)
    exact = et._crps_quantile_bregman_divergence(qa15, qb15, quantiles=taus.tolist())
    assert exact.shape == (3, 4)
    assert np.all(exact > 0.0)

    # Check [0, 0] sample numerically with fine grid
    w = np.empty_like(taus)
    w[0] = 0.5 * (taus[0] + taus[1])
    w[1:-1] = 0.5 * (taus[2:] - taus[:-2])
    w[-1] = 1.0 - 0.5 * (taus[-2] + taus[-1])
    lo = min(float(qa15[0, 0, 0]), float(qb15[0, 0, 0])) - 0.1
    hi = max(float(qa15[0, 0, -1]), float(qb15[0, 0, -1])) + 0.1
    z_grid = np.linspace(lo, hi, 40_000)
    fa = np.sum((qa15[0, 0, :, None] <= z_grid[None, :]) * w[:, None], axis=0)
    fb = np.sum((qb15[0, 0, :, None] <= z_grid[None, :]) * w[:, None], axis=0)
    num_int = float(np.trapezoid((fa - fb) ** 2, z_grid))
    assert exact[0, 0] == pytest.approx(num_int, rel=5e-4, abs=1e-4)

    # NaN propagation
    qa_nan = qa15.copy()
    qa_nan[1, 2, 3] = np.nan
    div_nan = et._crps_quantile_bregman_divergence(qa_nan, qb15, quantiles=taus.tolist())
    assert np.isnan(div_nan[1, 2]) and np.isfinite(div_nan[0, 0])

    # panel_bregman_clark_west integration for loss_type="crps"
    y_3d = rng.normal(0.0, 1.0, size=(30, 2))
    q_b = np.broadcast_to(stats.norm.ppf(taus)[None, None, :], (30, 2, len(taus))).copy()
    q_a = q_b + 0.3 * rng.normal(0.0, 1.0, size=(30, 2, 1))
    loss_a = sc.trapezoidal_crps(q_a, y_3d, STAGE1_QUANTILES)
    loss_b = sc.trapezoidal_crps(q_b, y_3d, STAGE1_QUANTILES)
    cw_crps = et.panel_bregman_clark_west(
        loss_a, loss_b, pred_a=q_a, pred_b=q_b, loss_type="crps", quantiles=STAGE1_QUANTILES, horizon=1,
    )
    assert cw_crps["mean_adjustment"] > 0.0
    assert math.isfinite(cw_crps["statistic"]) and 0.0 <= cw_crps["p_value"] <= 1.0

    # Strict validation checks
    with pytest.raises(ValueError, match="Unsupported loss_type"):
        et.panel_bregman_clark_west(loss_a, loss_b, loss_type="pinball")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loss_type='mse'"):
        et.panel_bregman_clark_west(loss_a, loss_b, pred_a=q_a, pred_b=q_b, loss_type="mse")
    with pytest.raises(ValueError, match="quantiles"):
        et.panel_bregman_clark_west(loss_a, loss_b, pred_a=q_a, pred_b=q_b, loss_type="crps")
    with pytest.raises(ValueError, match="loss_type='crps'"):
        et.panel_bregman_clark_west(loss_a, loss_b, pred_a=y_3d, pred_b=y_3d, loss_type="crps", quantiles=STAGE1_QUANTILES)


# --- B8: Zero-secret RunPod --status / --stop CLI & OOD 53c1 manifest builder ---


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def test_b8_pod_sync_status_and_stop_zero_secret_mocked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    secret_key = "rpa_SUPER_SECRET_TEST_KEY_12345"
    secret_ip = "203.0.113.42"
    secret_port = 54321
    monkeypatch.setenv("RUNPOD_API_KEY", secret_key)

    seen_bodies: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeHTTPResponse:
        _ = timeout
        body = json.loads(req.data.decode("utf-8"))
        seen_bodies.append(body)
        if "StopPod" in body["query"]:
            return _FakeHTTPResponse({
                "data": {
                    "podStop": {
                        "id": body["variables"]["input"]["podId"],
                        "desiredStatus": "EXITED",
                        "leakedIp": secret_ip,
                    }
                }
            })
        return _FakeHTTPResponse({
            "data": {
                "pod": {
                    "id": body["variables"]["podId"],
                    "desiredStatus": "RUNNING",
                    "runtime": {
                        "ports": [{"ip": secret_ip, "isIpPublic": True, "privatePort": 22, "publicPort": secret_port, "type": "tcp"}]
                    },
                }
            }
        })

    with patch.object(pod_sync_ssh.urllib.request, "urlopen", side_effect=_fake_urlopen):
        rc_status = pod_sync_ssh.main(["--pod-id", "pod_abc123", "--status"])
        out_status = capsys.readouterr().out
        assert rc_status == 0
        assert out_status.strip() == "OK: Pod pod_abc123 status=RUNNING"
        for leak in (secret_key, secret_ip, str(secret_port), "ports", "runtime"):
            assert leak not in out_status

        rc_stop = pod_sync_ssh.main(["--pod-id", "pod_abc123", "--stop"])
        out_stop = capsys.readouterr().out
        assert rc_stop == 0
        assert out_stop.strip() == "OK: Stopped pod pod_abc123 desiredStatus=EXITED"
        for leak in (secret_key, secret_ip, str(secret_port), "leakedIp"):
            assert leak not in out_stop

    assert "PodById" in seen_bodies[0]["query"]
    assert seen_bodies[0]["variables"] == {"podId": "pod_abc123"}
    assert "podStop" in seen_bodies[1]["query"]
    assert seen_bodies[1]["variables"] == {"input": {"podId": "pod_abc123"}}

    # Missing pod id fails cleanly
    assert pod_sync_ssh.main(["--status"]) == 1
    assert pod_sync_ssh.main(["--stop"]) == 1
    _ = io.StringIO()


def test_b8_pod_sync_status_sanitizes_unexpected_status_token(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_SECRET_XYZ")

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeHTTPResponse:
        _ = req, timeout
        return _FakeHTTPResponse({"data": {"pod": {"id": "p1", "desiredStatus": "203.0.113.9:2222 leaked"}}})

    with patch.object(pod_sync_ssh.urllib.request, "urlopen", side_effect=_fake_urlopen):
        assert pod_sync_ssh.main(["--pod-id", "p1", "--status"]) == 0
    out = capsys.readouterr().out
    assert out.strip() == "OK: Pod p1 status=UNKNOWN"
    assert "203.0.113.9" not in out and "rpa_SECRET_XYZ" not in out


def test_b8_build_ood_53c1_manifest_and_check(tmp_path: Path) -> None:
    assert ood_manifest.main(["--out-dir", str(tmp_path)]) == 0
    assert ood_manifest.main(["--out-dir", str(tmp_path), "--check"]) == 0

    manifest = json.loads((tmp_path / "manifest_ood_53c1.json").read_text(encoding="utf-8"))
    taxonomy = json.loads((tmp_path / "exit_taxonomy_53c1.json").read_text(encoding="utf-8"))
    assert manifest["n_tickers"] == 65
    assert len(manifest["buckets"]["A_distress_bankruptcy"]) == 23
    assert len(manifest["buckets"]["B_ma_buyout"]) == 12
    assert len(manifest["buckets"]["C_unseen_survivor"]) == 30
    assert len(manifest["fnspid_2020_07_02_truncation_audit"]["truncated_distress_tickers"]) == 17
    assert len(manifest["fnspid_2020_07_02_truncation_audit"]["truncated_ma_tickers"]) == 15
    assert taxonomy["PACW"]["haircut"] == -0.55
    assert taxonomy["FTCH"]["haircut"] == -0.3
    assert taxonomy["VMW"]["haircut"] == 0.0

    if (MAIN_OOD_DIR / "manifest_ood_53c1.json").is_file() and (MAIN_OOD_DIR / "exit_taxonomy_53c1.json").is_file():
        assert ood_manifest.main(["--out-dir", str(MAIN_OOD_DIR), "--check"]) == 0


def test_partial_horizon_nan_predelisting_seam_in_oos_pipeline() -> None:
    """Pre-delisting rows with valid_eff=True and partial-horizon NaN targets must never poison OOS metrics or WQL."""
    rng = np.random.default_rng(314)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)
    t_oos, n_k, n_h = 60, 2, 10
    preds = (0.015 * z_q)[None, None, None, :] + np.zeros((t_oos, n_k, n_h, 1))
    targets = rng.normal(0.0, 0.015, size=(t_oos, n_k, n_h))
    # Simulate ticker 1 pre-delisting: valid_eff=True, h=1..4 finite, h=5..10 NaN on last 15 bars
    targets[-15:, 1, 4:] = np.nan
    # Also simulate ticker 1 having NaN at h=1 on last bar with valid_eff=True
    targets[-1:, 1, 0] = np.nan
    vm = np.ones((t_oos, n_k), dtype=bool)
    fids = np.repeat(np.array([1, 2, 3], dtype=np.int64), 20)
    stitched = {
        "raw_preds": preds,
        "cal_preds": preds * 1.05,
        "targets": targets,
        "valid_mask": vm,
        "fold_ids": fids,
        "fold_boundaries": np.array([0, 20, 40, 60], dtype=np.int64),
    }

    audit = op.audit_stitched_oos_model(
        stitched, quantiles=STAGE1_QUANTILES, alpha=0.10, anchor_horizons=(1, 5, 10),
        mc_samples=60, seed=5,
    )
    for key in (
        "raw_crps", "cal_crps", "raw_wql", "cal_wql", "raw_winkler", "cal_winkler",
        "raw_fz0", "cal_fz0", "raw_fzg", "cal_fzg", "raw_es_pareto", "cal_es_pareto",
        "raw_crps_h1", "cal_crps_h5", "cal_crps_h10", "cal_wql_h5", "cal_wql_h10",
    ):
        assert math.isfinite(audit[key]), f"{key} is not finite: {audit[key]}"

    per_fold = op.compute_per_fold_oos_breakdown(
        {"m1": stitched}, quantiles=STAGE1_QUANTILES, alpha=0.10, mc_samples=40, seed=5,
    )
    for f_metrics in per_fold["m1"].values():
        for mk in ("cal_crps", "raw_crps", "cal_winkler", "raw_winkler", "cal_fz0", "raw_fz0"):
            assert math.isfinite(f_metrics[mk]), f"per_fold {mk} not finite: {f_metrics[mk]}"

    # _loss_cubes must scale WQL strictly over finite targets for each horizon
    low_i = int(np.argmin(np.abs(taus - 0.05)))
    hi_i = int(np.argmin(np.abs(taus - 0.95)))
    es_cal = sc.trapezoidal_es(stitched["cal_preds"], STAGE1_QUANTILES, beta=0.05)
    cubes = op._loss_cubes(
        stitched["cal_preds"], targets, vm,
        stitched["cal_preds"][..., low_i], stitched["cal_preds"][..., hi_i], es_cal, taus, 0.10,
    )
    for hi in (0, 4, 9):
        fin_mask = vm & np.isfinite(targets[:, :, hi])
        assert np.all(np.isfinite(cubes["wql"][:, :, hi][fin_mask]))
        assert np.all(np.isnan(cubes["wql"][:, :, hi][~fin_mask]))

    # compare_stitched_oos_models must not raise ValueError("No valid days shared across models")
    rep = op.compare_stitched_oos_models(
        {"m1": stitched, "m2": {**stitched, "cal_preds": preds * 1.15}},
        reference_model="m1", mc_samples=40, n_boot=40, seed=5,
    )
    assert math.isfinite(rep["models"]["m1"]["cal_wql_h10"])
    assert math.isfinite(rep["pairwise"]["m2"]["h10"]["wql"]["dm_statistic"])

    # Also verify online ACI loop forwards q_med_r cleanly under extreme negative eta
    t_c, t_t = 30, 10
    q_c = np.broadcast_to((0.08 * z_q)[None, None, None, :], (t_c, 1, 1, len(taus))).copy()
    q_t = np.broadcast_to((0.08 * z_q)[None, None, None, :], (t_t, 1, 1, len(taus))).copy()
    y_c = np.zeros((t_c, 1, 1), dtype=np.float64)
    y_t = np.zeros((t_t, 1, 1), dtype=np.float64)
    res_aci = cqr.calibrate_panel_asymmetric_cqr_aci(
        q_c, y_c, q_t, y_t, quantiles=STAGE1_QUANTILES, alpha=0.10, gamma=0.05, window_size=30,
    )
    assert np.all(res_aci.lower_cal <= -1e-6 + 1e-12)
    assert np.all(res_aci.upper_cal >= 1e-6 - 1e-12)

