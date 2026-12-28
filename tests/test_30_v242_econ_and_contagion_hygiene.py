"""Contract suite 30: v2.4.2 econometric docstrings, CRPS-CW guard, --pareto-tail wiring, and T4 NaN gradient hygiene."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import stats  # type: ignore[import-untyped]

from scripts import run_stage1_oos_eval as oos_cli
from src.evaluation import econometric_tests as et
from src.evaluation import oos_pipeline as op
from src.evaluation import stage1_scoring as sc
from src.models.quantile_losses import STAGE1_QUANTILES
from src.stage1.contagion import (
    CrossAssetContagionBlock,
    compute_cross_sectional_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_du_escanciano_misattribution_and_accurate_docstrings() -> None:
    for rel_path in (
        "src/evaluation/econometric_tests.py",
        "src/evaluation/oos_pipeline.py",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        lowered = text.lower()
        assert "du & escanciano" not in lowered, f"Found Du & Escanciano in {rel_path}"
        assert "du and escanciano" not in lowered, f"Found Du and Escanciano in {rel_path}"

    doc = et.acerbi_szekely_z2_nonoverlapping.__doc__ or ""
    assert "Acerbi" in doc and "Z2" in doc
    assert "Hommel" in doc and "Wilson" in doc and "HMP" in doc
    assert "stride" in doc.lower() and "non-overlapping" in doc.lower()

    cs_doc = compute_cross_sectional_context.__doc__ or ""
    assert "standardized" in cs_doc.lower()
    assert "revin" in cs_doc.lower()


def test_z2_nonoverlap_median_p_and_oos_pipeline_logging(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    sigma, beta = 0.02, 0.05
    n_obs = 400
    y = rng.normal(0.0, sigma, size=n_obs)
    var_q = np.full(n_obs, sigma * float(stats.norm.ppf(beta)))
    es_pos = np.full(n_obs, sigma * float(stats.norm.pdf(stats.norm.ppf(beta)) / beta))

    res = et.acerbi_szekely_z2_nonoverlapping(
        y, var_q, es_pos, beta=beta, horizon=5, n_boot=200, seed=7, combination_mode="hommel",
    )
    assert math.isfinite(res["median_p_value"]) and 0.0 <= res["median_p_value"] <= 1.0
    assert math.isfinite(res["median_boot_pvalue"]) and 0.0 <= res["median_boot_pvalue"] <= 1.0

    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    z_q = stats.norm.ppf(taus)
    t_oos, n_k, n_h = 60, 2, 10
    preds = (0.015 * z_q)[None, None, None, :] + np.zeros((t_oos, n_k, n_h, 1))
    targets = 0.015 * rng.normal(0.0, 1.0, size=(t_oos, n_k, n_h))
    stitched = {
        "raw_preds": preds,
        "cal_preds": preds * 1.02,
        "targets": targets,
        "valid_mask": np.ones((t_oos, n_k), dtype=bool),
        "fold_ids": np.repeat(np.array([1, 2, 3], dtype=np.int64), 20),
        "fold_boundaries": np.array([0, 20, 40, 60], dtype=np.int64),
    }

    report, summary_path = op.run_oos_evaluation_and_emit_summary(
        "t30_median_p_check",
        {"m1": stitched},
        reference_model="m1",
        runs_dir=tmp_path,
        anchor_horizons=(1, 5, 10),
        mc_samples=60,
        n_boot=40,
        seed=3,
        pareto_tail=False,
    )
    audit = report["models"]["m1"]
    for key in (
        "left_z2_boot_median_p_h1",
        "left_z2_boot_median_p_h5",
        "left_z2_boot_median_p_h10",
        "left_z2_boot_median_p",
        "left_z2_nonoverlap_median_p_h5",
        "left_z2_nonoverlap_median_p_h10",
        "left_z2_nonoverlap_median_p",
    ):
        assert key in audit, f"Missing {key} in audit output"
        assert math.isfinite(audit[key]) and 0.0 <= audit[key] <= 1.0

    assert audit["left_z2_boot_median_p"] == pytest.approx(
        float(np.mean([audit["left_z2_boot_median_p_h1"], audit["left_z2_boot_median_p_h5"], audit["left_z2_boot_median_p_h10"]]))
    )
    assert report["config"]["pareto_tail"] is False

    oos_report = json.loads((tmp_path / "t30_median_p_check" / "oos_report.json").read_text(encoding="utf-8"))
    assert oos_report["config"]["pareto_tail"] is False
    assert "left_z2_boot_median_p_h1" in oos_report["models"]["m1"]
    assert "left_z2_nonoverlap_median_p_h5" in oos_report["models"]["m1"]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "left_z2_boot_median_p_h1" in summary["metrics"]
    assert "left_z2_nonoverlap_median_p_h5" in summary["metrics"]


def test_panel_bregman_clark_west_crps_warning_guard() -> None:
    rng = np.random.default_rng(42)
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    t_len, n_k = 30, 3
    y = rng.normal(0.0, 1.0, size=(t_len, n_k))
    q_b = np.broadcast_to(stats.norm.ppf(taus)[None, None, :], (t_len, n_k, taus.size)).copy()
    q_a = q_b + 0.1 * rng.normal(0.0, 1.0, size=(t_len, n_k, 1))
    loss_a = sc.trapezoidal_crps(q_a, y, STAGE1_QUANTILES)
    loss_b = sc.trapezoidal_crps(q_b, y, STAGE1_QUANTILES)

    with pytest.warns(UserWarning, match="Clark & West 2007"):
        res_warn = et.panel_bregman_clark_west(
            loss_a, loss_b, pred_a=q_a, pred_b=q_b, loss_type="crps", quantiles=STAGE1_QUANTILES,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_ok = et.panel_bregman_clark_west(
            loss_a, loss_b, pred_a=q_a, pred_b=q_b, loss_type="crps",
            quantiles=STAGE1_QUANTILES, allow_nested_population_null=True,
        )
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert res_warn["statistic"] == pytest.approx(res_ok["statistic"])
    assert res_warn["mean_adjustment"] == pytest.approx(res_ok["mean_adjustment"])

    # MSE path must not warn
    with warnings.catch_warnings(record=True) as mse_caught:
        warnings.simplefilter("always")
        et.panel_bregman_clark_west(
            loss_a, loss_b, pred_a=y + 0.1, pred_b=y, loss_type="mse",
        )
    assert not [w for w in mse_caught if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("alpha_init", [0.0, 0.7])
def test_contagion_block_masked_nan_produces_finite_outputs_and_gradients(alpha_init: float) -> None:
    torch.manual_seed(17)
    d_repr = 32
    block = CrossAssetContagionBlock(d_repr=d_repr, n_inducing=8, n_heads=4, dropout=0.0)
    with torch.no_grad():
        block.alpha_cs.fill_(alpha_init)

    bsz, n_assets, seq_len = 2, 10, 12
    h_base = torch.randn(bsz, n_assets, d_repr)
    x_endo = torch.randn(bsz, n_assets, seq_len, 3)
    x_text = torch.randn(bsz, n_assets, seq_len, 17)
    valid_mask = torch.ones(bsz, n_assets, dtype=torch.bool)
    valid_mask[0, [2, 7, 9]] = False
    valid_mask[1, :] = False  # Exercise all-masked row fallback too

    h_dirty = h_base.clone()
    h_dirty[~valid_mask] = float("nan")
    h_dirty[0, 2, 0] = float("inf")
    h_dirty[0, 7, 1] = float("-inf")
    h_dirty.requires_grad_(True)

    x_endo_dirty = x_endo.clone()
    x_endo_dirty[~valid_mask] = float("nan")
    x_text_dirty = x_text.clone()
    x_text_dirty[~valid_mask] = float("nan")

    out = block(h_dirty, x_endo_dirty, valid_mask=valid_mask, x_text=x_text_dirty)
    assert out.shape == (bsz, n_assets, d_repr)
    assert torch.isfinite(out).all(), "Contagion block output contains non-finite values"

    loss = out[valid_mask].pow(2).sum() + 0.01 * out[~valid_mask].pow(2).sum()
    loss.backward()

    assert h_dirty.grad is not None
    assert torch.isfinite(h_dirty.grad[valid_mask]).all(), "Non-finite gradient on unmasked tickers"
    assert torch.isfinite(h_dirty.grad).all(), "Non-finite gradient on masked tickers (0 * NaN leak)"
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_run_stage1_oos_eval_pareto_tail_cli_wiring(tmp_path: Path) -> None:
    parser = oos_cli.build_parser()
    base = ["--run-id", "r1", "--model-spec", "m=d1,d2"]
    assert parser.parse_args(base).pareto_tail is False
    assert parser.parse_args([*base, "--pareto-tail"]).pareto_tail is True
    assert parser.parse_args([*base, "--no-pareto-tail"]).pareto_tail is False

    # Verify main() forwards pareto_tail into run_oos_evaluation_and_emit_summary
    rng = np.random.default_rng(123)
    t_v2, t_te, n_k, n_h, q_len = 20, 20, 2, 10, len(STAGE1_QUANTILES)
    fold_dir = tmp_path / "fold1"
    fold_dir.mkdir()
    for fname, t_len in (("val2_predictions.pt", t_v2), ("test_predictions.pt", t_te)):
        torch.save(
            {
                "preds": torch.from_numpy(np.sort(rng.normal(0.0, 0.02, size=(t_len, n_k, n_h, q_len)), axis=-1)),
                "targets": torch.from_numpy(rng.normal(0.0, 0.02, size=(t_len, n_k, n_h))),
                "valid_mask": torch.ones((t_len, n_k), dtype=torch.bool),
            },
            fold_dir / fname,
        )

    captured: dict[str, object] = {}
    orig_fn = op.run_oos_evaluation_and_emit_summary

    def _spy(*args: object, **kwargs: object):
        captured["pareto_tail"] = kwargs.get("pareto_tail")
        return orig_fn(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(oos_cli, "run_oos_evaluation_and_emit_summary", side_effect=_spy):
        rc = oos_cli.main([
            "--run-id", "cli_no_pareto",
            "--model-spec", f"m={fold_dir}",
            "--runs-dir", str(tmp_path / "runs"),
            "--no-pareto-tail",
            "--mc-samples", "40",
            "--n-boot", "20",
        ])
    assert rc == 0
    assert captured["pareto_tail"] is False
    rep = json.loads((tmp_path / "runs" / "cli_no_pareto" / "oos_report.json").read_text(encoding="utf-8"))
    assert rep["config"]["pareto_tail"] is False
    assert rep["models"]["m"]["pareto_tail_enabled"] == 0.0
