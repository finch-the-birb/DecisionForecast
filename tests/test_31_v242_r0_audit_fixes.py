"""Contract suite 31: v2.4.2 Category I audit fixes (R-01, R-03, R-08, R-09, R-10)."""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy import integrate, stats  # type: ignore[import-untyped]
from torch.utils.data import DataLoader, Dataset

from scripts import run_stage1_oos_eval as oos_cli
from scripts import run_stage2_socp as s2_cli
from src.evaluation import econometric_tests as et
from src.models.quantile_losses import (
    STAGE1_QUANTILES,
    ScaleNormalizedCRPSWinklerLoss,
    ScaleNormalizedTrapezoidalCRPSLoss,
)
from src.stage1 import IdentityFusion
from src.stage1.contagion import CrossAssetContagionBlock
from src.stage1.contracts import Stage1Output
from src.stage1.fusions import apply_excess_loss_ogm_ge
from src.stage2.backtest import (
    compute_correlated_null_dsr,
    compute_dsr_and_mintrl,
    compute_effective_n_trials,
    exact_corr_normal_max,
    exact_iid_normal_max,
)
from src.stage2.contracts import Stage2Config
from src.training import cli as train_cli
from src.training.engine import train_one_epoch
from src.training.evaluator import evaluate_and_export_fold

pytestmark = pytest.mark.smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_track4_extractor():
    mod_path = REPO_ROOT / "paper" / "scripts" / "extract_track4_numbers.py"
    spec = importlib.util.spec_from_file_location("extract_track4_numbers_t31", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# R-01: Exact order-statistic & correlated-null DSR helpers + docstring fix
# ---------------------------------------------------------------------------


def test_r01_docstring_and_exact_iid_normal_max() -> None:
    t4 = _load_track4_extractor()
    for fn in (compute_effective_n_trials, t4.compute_effective_n_trials):
        doc = fn.__doc__ or ""
        assert "Meucci" in doc or "participation ratio" in doc.lower()
        assert "not bailey" in doc.lower()

    assert exact_iid_normal_max(0.5) == 0.0
    assert exact_iid_normal_max(1.0) == 0.0
    assert exact_iid_normal_max(2.0) == pytest.approx(1.0 / math.sqrt(math.pi), abs=1e-12)

    # Check high-precision agreement across small, medium, and large integer m.
    for m_int in (2, 3, 5, 14, 100, 500, 1000):
        ref, _ = integrate.quad(
            lambda z, m=m_int: float(m) * z * float(stats.norm.pdf(z)) * (float(stats.norm.cdf(z)) ** (m - 1)),
            -10.0,
            10.0,
            epsabs=1e-11,
            epsrel=1e-11,
        )
        got_bt = exact_iid_normal_max(float(m_int))
        got_t4 = t4.exact_iid_normal_max(float(m_int))
        assert got_bt == pytest.approx(ref, abs=1e-9)
        assert got_t4 == pytest.approx(got_bt, abs=1e-13)

    # Strictly increasing and strictly positive on (1, 10].
    grid = [1.0, 1.05, 1.2, 1.5, 2.0, 2.5, 5.0, 10.0]
    vals = [exact_iid_normal_max(m) for m in grid]
    for prev, cur in itertools.pairwise(vals):
        assert cur > prev > 0.0 or (prev == 0.0 and cur > 0.0)


def test_r01_exact_corr_normal_max_and_correlated_null_dsr() -> None:
    t4 = _load_track4_extractor()
    assert exact_corr_normal_max(np.array([[1.0]])) == 0.0
    assert t4.exact_corr_normal_max(np.array([[1.0]])) == 0.0

    # All-ones correlation matrix (M=5 perfectly correlated normals): E[max(Z,...,Z)] = E[Z] = 0.0.
    c_ones = np.ones((5, 5), dtype=np.float64)
    assert exact_corr_normal_max(c_ones, n_mc=50_000, seed=42) == pytest.approx(0.0, abs=1e-7)

    # Identity M=5 must match exact_iid_normal_max(5) within MC standard error.
    c_eye = np.eye(5, dtype=np.float64)
    mc_eye = exact_corr_normal_max(c_eye, n_mc=100_000, seed=42)
    assert mc_eye == pytest.approx(exact_iid_normal_max(5.0), abs=0.01)

    # Equicorrelated rho=0.8 lies strictly between 0 and iid max.
    c_rho = np.full((5, 5), 0.8, dtype=np.float64)
    np.fill_diagonal(c_rho, 1.0)
    mc_rho = exact_corr_normal_max(c_rho, n_mc=50_000, seed=42)
    assert 0.0 < mc_rho < mc_eye

    # Exact scale: sr_star_daily = E[max G_i] / sqrt(T - 1), no extra s_cross factor.
    dsr_c, sr_star = compute_correlated_null_dsr(
        0.10, n_obs=253, skew=0.0, kurt_pearson=3.0, corr_matrix=c_rho, n_mc=50_000, seed=42,
    )
    dsr_t4, sr_star_t4 = t4.compute_correlated_null_dsr(
        0.10, n_obs=253, skew=0.0, kurt_pearson=3.0, corr_matrix=c_rho, n_mc=50_000, seed=42,
    )
    assert sr_star == pytest.approx(mc_rho / math.sqrt(252.0), abs=1e-12)
    assert sr_star_t4 == pytest.approx(sr_star, abs=1e-12)
    assert dsr_t4 == pytest.approx(dsr_c, abs=1e-12)
    assert 0.0 < dsr_c < 1.0

    # Higher correlation -> lower null hurdle -> higher DSR.
    dsr_eye, sr_star_eye = compute_correlated_null_dsr(
        0.10, n_obs=253, skew=0.0, kurt_pearson=3.0, corr_matrix=c_eye, n_mc=50_000, seed=42,
    )
    assert sr_star_eye > sr_star
    assert dsr_c > dsr_eye

    # Monotonicity parity of compute_dsr_and_mintrl across backtest and extractor.
    rng = np.random.default_rng(7)
    ret = rng.normal(0.001, 0.01, size=250)
    bt_1, _ = compute_dsr_and_mintrl(ret, n_trials=1.0, sr_trials_std_daily=0.02)
    bt_105, _ = compute_dsr_and_mintrl(ret, n_trials=1.05, sr_trials_std_daily=0.02)
    t4_105 = t4.compute_dsr_and_mintrl(ret, n_trials=1.05, sr_trials_std_daily=0.02)
    assert bt_1 is not None and bt_105 is not None
    assert bt_1 > bt_105
    assert bt_105 == pytest.approx(t4_105["dsr"], abs=1e-12)


# ---------------------------------------------------------------------------
# R-03: _select_nested_val2_config uses val2_rf_daily and strict 5 bps filter
# ---------------------------------------------------------------------------


def test_r03_select_nested_val2_config_rf_and_strict_5bps() -> None:
    t_v2, n_a, h_len, q_len = 50, 4, 10, len(STAGE1_QUANTILES)
    q_hat = torch.zeros((t_v2, n_a, h_len, q_len), dtype=torch.float32)
    sig_h = torch.full((t_v2, n_a, h_len), 0.01, dtype=torch.float32)
    vm = torch.ones((t_v2, n_a), dtype=torch.bool)
    fold_inputs = {
        "val2_out": Stage1Output(q_hat=q_hat, sigma_h=sig_h, valid_mask=vm),
        "val2_targets": np.zeros((t_v2, n_a, h_len), dtype=np.float64),
        "quantiles": list(STAGE1_QUANTILES),
    }
    val2_rf = np.linspace(0.0001, 0.0005, t_v2, dtype=np.float64)
    base_cfg = Stage2Config.from_mapping({"cost_bps_grid": [0.0, 5.0, 10.0]})

    seen_rf_lengths: list[int] = []
    seen_rf_vals: list[np.ndarray] = []

    def _fake_backtest(*args: object, **kwargs: object) -> dict[str, object]:
        rf_in = kwargs.get("rf_daily")
        assert isinstance(rf_in, np.ndarray)
        seen_rf_lengths.append(int(rf_in.size))
        seen_rf_vals.append(rf_in.copy())
        cfg_in = kwargs["cfg"]
        assert isinstance(cfg_in, Stage2Config)
        # Deliberately put highest Sharpe at 0 bps so only strict 5 bps filtering selects h_reb=10.
        sr_5 = 2.5 if (cfg_in.rebalance_every == 10 and cfg_in.scale_ewma_lambda == 0.90 and cfg_in.n_factors == 5) else 0.5
        return {
            "portfolios": [
                {"strategy_name": "Port-3", "cost_bps": 0.0, "net_sharpe": 99.0},
                {"strategy_name": "Port-3", "cost_bps": 5.0, "net_sharpe": sr_5},
                {"strategy_name": "Port-3", "cost_bps": 10.0, "net_sharpe": -1.0},
            ]
        }

    with patch.object(s2_cli, "run_stage2_ablation_backtest", side_effect=_fake_backtest):
        best_cfg, info = s2_cli._select_nested_val2_config(fold_inputs, base_cfg, val2_rf_daily=val2_rf)

    split = max(20, int(0.60 * t_v2))
    assert seen_rf_lengths and all(ln == t_v2 - split for ln in seen_rf_lengths)
    assert np.allclose(seen_rf_vals[0], val2_rf[split:])
    assert best_cfg.rebalance_every == 10
    assert best_cfg.scale_ewma_lambda == 0.90
    assert best_cfg.n_factors == 5
    assert info["selected"] is not None
    assert info["selected"]["val2_port3_5bps_sharpe"] == pytest.approx(2.5)
    assert info["selected"]["val2_port3_sharpe"] == pytest.approx(2.5)

    # If 5 bps is missing, never fall back to 0 bps.
    def _fake_no_5bps(*args: object, **kwargs: object) -> dict[str, object]:
        return {"portfolios": [{"strategy_name": "Port-3", "cost_bps": 0.0, "net_sharpe": 50.0}]}

    with patch.object(s2_cli, "run_stage2_ablation_backtest", side_effect=_fake_no_5bps):
        best_cfg2, info2 = s2_cli._select_nested_val2_config(fold_inputs, base_cfg, val2_rf_daily=val2_rf)
    assert info2["selected"] is None
    assert best_cfg2 == base_cfg
    assert all(rec["val2_port3_5bps_sharpe"] == -float("inf") for rec in info2["grid"])


# ---------------------------------------------------------------------------
# R-08: --pareto-tail default is False and help clarifies unconditional output
# ---------------------------------------------------------------------------


def test_r08_pareto_tail_default_false_and_help() -> None:
    parser = oos_cli.build_parser()
    args = parser.parse_args(["--run-id", "r", "--model-spec", "m=d1"])
    assert args.pareto_tail is False
    help_text = parser.format_help()
    assert "cal_fz0_pareto" in help_text
    assert "pareto_tail_enabled" in help_text


# ---------------------------------------------------------------------------
# R-09: Unbiased piecewise-linear CDF quadrature in _crps_quantile_bregman_divergence
# ---------------------------------------------------------------------------


def test_r09_pwl_bregman_divergence_unbiased_and_edge_cases() -> None:
    taus = np.asarray(STAGE1_QUANTILES, dtype=np.float64)
    # Compare F_b = N(0, 1) and F_a = N(0.3, 1.4^2) against high-res true L2 CDF divergence.
    z_grid = np.linspace(-10.0, 10.0, 200_001)
    true_diff = stats.norm.cdf(z_grid, loc=0.3, scale=1.4) - stats.norm.cdf(z_grid, loc=0.0, scale=1.0)
    true_div = float(np.trapezoid(true_diff * true_diff, z_grid))

    q_b = stats.norm.ppf(taus)
    q_a = stats.norm.ppf(taus, loc=0.3, scale=1.4)
    got_div = float(et._crps_quantile_bregman_divergence(q_a, q_b, taus))
    rel_err = abs(got_div - true_div) / true_div
    assert rel_err < 0.02, f"Relative error {rel_err:.4%} >= 2% (got={got_div:.6f}, true={true_div:.6f})"

    # Zero divergence when identical; symmetric; handles duplicate knots and non-finite safely.
    assert float(et._crps_quantile_bregman_divergence(q_a, q_a, taus)) == pytest.approx(0.0, abs=1e-14)
    assert float(et._crps_quantile_bregman_divergence(q_b, q_a, taus)) == pytest.approx(got_div, abs=1e-12)

    q_dup_a = np.array([0.0, 0.0, 1.0, 1.0])
    q_dup_b = np.array([0.0, 0.5, 0.5, 1.0])
    taus_4 = np.array([0.1, 0.4, 0.6, 0.9])
    dup_div = float(et._crps_quantile_bregman_divergence(q_dup_a, q_dup_b, taus_4))
    assert math.isfinite(dup_div) and dup_div > 0.0

    q_nan = q_a.copy()
    q_nan[3] = np.nan
    assert np.isnan(et._crps_quantile_bregman_divergence(q_nan, q_b, taus))

    # Batched [3, 2, Q] matches scalar values elementwise.
    pa_batch = np.broadcast_to(q_a, (3, 2, taus.size)).copy()
    pb_batch = np.broadcast_to(q_b, (3, 2, taus.size)).copy()
    pb_batch[1, 0] = q_a
    batch_out = et._crps_quantile_bregman_divergence(pa_batch, pb_batch, taus)
    assert batch_out.shape == (3, 2)
    assert batch_out[0, 0] == pytest.approx(got_div, abs=1e-12)
    assert batch_out[1, 0] == pytest.approx(0.0, abs=1e-14)

    # Single quantile Q=1 -> |q_a - q_b|.
    assert float(et._crps_quantile_bregman_divergence([2.5], [1.0], [0.5])) == pytest.approx(1.5, abs=1e-12)


# ---------------------------------------------------------------------------
# R-10: Seed order, evaluator summary fields, scoped contagion NaN, target_valid_mask
# ---------------------------------------------------------------------------


def test_r10_cli_seeds_before_build_forecaster() -> None:
    call_order: list[str] = []
    cfg = OmegaConf.create({"experiment": {"name": "seed_order"}, "train": {"dry_run": False, "seed": 77}})

    with (
        patch.object(train_cli, "set_seed", side_effect=lambda s: call_order.append(f"seed:{s}")),
        patch.object(
            train_cli,
            "build_stage1_dataloaders",
            side_effect=lambda _c: (call_order.append("loaders") or (None, None, None, None, None, {})),
        ),
        patch.object(
            train_cli,
            "build_stage1_forecaster",
            side_effect=lambda _c, cache_meta=None: (call_order.append("forecaster") or object()),
        ),
        patch.object(train_cli, "fit_stage1_forecaster", return_value={"ok": 1.0}),
    ):
        train_cli.execute_from_config(cfg)

    assert call_order.index("seed:77") < call_order.index("forecaster")


def test_r10_evaluator_records_amp_and_gpu_name(tmp_path: Path) -> None:
    t_len, n_a, h_len, q_len = 8, 2, 4, len(STAGE1_QUANTILES)

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion = IdentityFusion()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_endo: torch.Tensor, *_args: object, **kwargs: object) -> Stage1Output:
            bsz, na = x_endo.shape[:2]
            base = torch.linspace(-0.02, 0.02, q_len).view(1, 1, 1, q_len).expand(bsz, na, h_len, q_len).clone()
            return Stage1Output(
                q_hat=base + self.anchor,
                sigma_h=torch.full((bsz, na, h_len), 0.01),
                valid_mask=kwargs.get("valid_mask"),  # type: ignore[arg-type]
            )

        forward_panel = forward

    class _DummyDS(Dataset[dict[str, torch.Tensor]]):
        def __len__(self) -> int:
            return t_len

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "x_endo": torch.zeros(n_a, 6, 3),
                "y": torch.zeros(n_a, h_len),
                "valid_mask": torch.ones(n_a, dtype=torch.bool),
                "scale_sigma": torch.full((n_a, h_len), 0.01),
            }

    loader = DataLoader(_DummyDS(), batch_size=4)
    cfg = OmegaConf.create({
        "backbone": {"name": "dummy"},
        "fusion": {"name": "none"},
        "data": {"horizon": h_len, "quantiles": list(STAGE1_QUANTILES)},
        "train": {"seed": 42, "amp_bf16": True, "calibration": {"mode": "raw", "alpha": 0.10}},
    })
    crit = ScaleNormalizedTrapezoidalCRPSLoss(quantiles=STAGE1_QUANTILES)
    evaluate_and_export_fold(
        _DummyModel(),  # type: ignore[arg-type]
        loader,
        loader,
        crit,
        cfg,
        torch.device("cpu"),
        output_dir=tmp_path / "out",
        run_id="r10_meta",
        runs_dir=tmp_path / "runs",
    )
    summary = json.loads((tmp_path / "runs" / "r10_meta" / "summary.json").read_text(encoding="utf-8"))
    assert summary["effective_amp_bf16"] is False
    assert isinstance(summary["gpu_name"], str) and len(summary["gpu_name"]) > 0
    metrics_json = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["effective_amp_bf16"] is False
    assert metrics_json["gpu_name"] == summary["gpu_name"]


def test_r10_contagion_active_nan_propagates_and_inactive_nan_clean() -> None:
    torch.manual_seed(11)
    block = CrossAssetContagionBlock(d_repr=16, n_inducing=4, n_heads=2, dropout=0.0)
    bsz, n_assets, seq_len = 2, 5, 6
    x_endo = torch.randn(bsz, n_assets, seq_len, 3)
    valid_mask = torch.ones(bsz, n_assets, dtype=torch.bool)
    valid_mask[0, 3] = False

    # Inactive NaN must stay completely clean in forward and backward.
    h_inact = torch.randn(bsz, n_assets, 16)
    h_inact[0, 3] = float("nan")
    h_inact.requires_grad_(True)
    out_inact = block(h_inact, x_endo, valid_mask=valid_mask)
    assert torch.isfinite(out_inact).all()
    out_inact.pow(2).sum().backward()
    assert h_inact.grad is not None and torch.isfinite(h_inact.grad).all()

    # Active NaN must NOT be silently zeroed out.
    h_act = torch.randn(bsz, n_assets, 16)
    h_act[0, 1, 0] = float("nan")
    out_act = block(h_act, x_endo, valid_mask=valid_mask)
    assert torch.isnan(out_act[0, 1, 0])


def test_r10_engine_and_ogm_respect_target_valid_mask() -> None:
    torch.manual_seed(5)
    bsz, n_a, h_len, q_len = 2, 3, 4, len(STAGE1_QUANTILES)
    base_q = torch.linspace(-0.02, 0.02, q_len).view(1, 1, 1, q_len).expand(bsz, n_a, h_len, q_len).clone()
    y = torch.zeros(bsz, n_a, h_len)
    y[0, 1, 2] = float("nan")
    tvm = torch.ones(bsz, n_a, h_len, dtype=torch.bool)
    tvm[0, 1, 2] = False
    vm = torch.ones(bsz, n_a, dtype=torch.bool)
    win_news = torch.ones(bsz, n_a, dtype=torch.bool)
    sig = torch.full((bsz, n_a, h_len), 0.01)

    p_ts = torch.nn.Parameter(torch.zeros(1))
    p_txt = torch.nn.Parameter(torch.zeros(1))
    diag = {
        "branch_preds": {
            "q_hat_ts_det": (base_q + p_ts.detach()).detach(),
            "q_hat_txt_live": base_q + 0.005 + p_txt,
            "q_hat_null": base_q.detach(),
            "win_has_news": win_news,
        }
    }
    p_ts.grad = torch.ones_like(p_ts)
    p_txt.grad = torch.ones_like(p_txt)
    ogm = apply_excess_loss_ogm_ge(
        diag,
        y,
        {"backbone": [p_ts], "text_fusion": [p_txt]},
        ogm_alpha=0.5,
        valid_mask=vm,
        target_valid_mask=tvm,
        quantiles=STAGE1_QUANTILES,
        scale_sigma=sig,
    )
    assert ogm["active"] == 1.0
    assert math.isfinite(ogm["loss_ts"]) and math.isfinite(ogm["loss_txt"]) and math.isfinite(ogm["loss_null"])

    # Also verify train_one_epoch runs cleanly with partial target_valid_mask + text aux + OGM-GE.
    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion = IdentityFusion()
            self.w_ts = torch.nn.Parameter(torch.tensor(0.0))
            self.w_txt = torch.nn.Parameter(torch.tensor(0.002))

        def parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
            return {"backbone": [self.w_ts], "head": [], "scale": [], "text_fusion": [self.w_txt]}

        def forward(self, x_endo: torch.Tensor, *_args: object, **kwargs: object) -> Stage1Output:
            b, n = x_endo.shape[:2]
            qb = base_q[:b, :n]
            q_out = qb + self.w_ts + self.w_txt
            return Stage1Output(
                q_hat=q_out,
                sigma_h=sig[:b, :n],
                valid_mask=kwargs.get("valid_mask"),  # type: ignore[arg-type]
                diagnostics={
                    "branch_preds": {
                        "q_hat_ts_det": (qb + self.w_ts).detach(),
                        "q_hat_txt_live": qb + self.w_txt,
                        "q_hat_null": qb.detach(),
                        "win_has_news": win_news[:b, :n],
                    }
                },
            )

        forward_panel = forward

    class _BatchDS(Dataset[dict[str, torch.Tensor]]):
        def __len__(self) -> int:
            return bsz

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "x_endo": torch.zeros(n_a, 6, 3),
                "y": y[idx],
                "valid_mask": vm[idx],
                "target_valid_mask": tvm[idx],
                "scale_sigma": sig[idx],
            }

    model = _FakeModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    crit = ScaleNormalizedCRPSWinklerLoss(quantiles=STAGE1_QUANTILES)
    stats_ep = train_one_epoch(
        model,  # type: ignore[arg-type]
        DataLoader(_BatchDS(), batch_size=bsz),
        opt,
        crit,
        torch.device("cpu"),
        quantiles=STAGE1_QUANTILES,
        lambda_text_aux=0.1,
        ogm_alpha=0.5,
    )
    assert math.isfinite(stats_ep["loss_text_aux_mean"])
    assert math.isfinite(stats_ep["ogm_rho_excess_mean"])
