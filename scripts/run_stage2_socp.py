"""CLI runner for Stage 2 Conformal Ellipsoidal SOCP walk-forward ablation backtests & Val-2 LoRA."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml  # type: ignore[import-untyped]
from scipy import stats  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2 import (
    STAGE2_DEFAULT_QUANTILES,
    Stage2Config,
    run_stage2_ablation_backtest,
)
from src.utils.run_summary import classify_exception_status, write_run_summary

log = logging.getLogger("run_stage2_socp")

_DEFAULT_CONFIG_PATH = Path("configs/stage2/default.yaml")


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``scripts/run_stage2_socp.py``."""
    parser = argparse.ArgumentParser(
        description="Run Stage 2 Conformal Ellipsoidal SOCP calibration/portfolio ladders and daily MTM backtests."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG_PATH,
        help="Path to Stage 2 YAML config (default: configs/stage2/default.yaml).",
    )
    parser.add_argument(
        "--fold-dirs",
        type=Path,
        nargs="*",
        default=None,
        help="Stage 1 fold artifact directories containing val2_predictions.pt and test_predictions.pt.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast correlated synthetic panel smoke test (N=24, T_val2=110, T_test=60, H=10, Q=15).",
    )
    parser.add_argument(
        "--rebalance-every",
        type=int,
        default=None,
        help="Override rebalance cadence h_reb in trading bars (e.g., 5 or 10).",
    )
    parser.add_argument(
        "--mean-mode",
        choices=("risk_only", "shrunk_mu"),
        default=None,
        help="Override expected return specification ('risk_only' or 'shrunk_mu').",
    )
    parser.add_argument(
        "--mu-shrink-c",
        type=float,
        default=None,
        help="Override median quantile shrinkage factor c in shrunk_mu mode.",
    )
    parser.add_argument(
        "--n-factors",
        type=int,
        default=None,
        help="Override Woodbury low-rank factor count K.",
    )
    parser.add_argument(
        "--enable-port5-lora",
        action="store_true",
        help="Enable Port-5 detached-radius Val-2 LoRA adaptation and post-adaptation recalibration.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="stage2_socp",
        help="Run identifier for <runs_dir>/<run_id>/{summary.json,stage2_report.json}.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("artifacts/runs"),
        help="Root directory for run summaries and Stage 2 reports (default: artifacts/runs).",
    )
    return parser


def _load_stage2_config(args: argparse.Namespace) -> Stage2Config:
    cfg_path = Path(args.config)
    raw_mapping: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, Mapping):
                raise TypeError(f"Expected YAML mapping in {cfg_path}, got {type(loaded).__name__}")
            raw_mapping = dict(loaded)
    elif cfg_path != _DEFAULT_CONFIG_PATH:
        raise FileNotFoundError(f"Stage 2 config file not found: {cfg_path}")

    cfg_dict = Stage2Config.from_mapping(raw_mapping).to_dict()
    if args.rebalance_every is not None:
        cfg_dict["rebalance_every"] = int(args.rebalance_every)
    if args.mean_mode is not None:
        cfg_dict["mean_mode"] = str(args.mean_mode)
    if args.mu_shrink_c is not None:
        cfg_dict["mu_shrink_c"] = float(args.mu_shrink_c)
    if args.n_factors is not None:
        cfg_dict["n_factors"] = int(args.n_factors)
    if bool(args.enable_port5_lora):
        cfg_dict["enable_port5_lora"] = True
    if bool(args.synthetic_smoke) and cfg_path == _DEFAULT_CONFIG_PATH:
        cfg_dict["lora_epochs"] = min(int(cfg_dict["lora_epochs"]), 2)
        cfg_dict["solver_max_iter"] = min(int(cfg_dict["solver_max_iter"]), 80)
        cfg_dict["bootstrap_reps"] = min(int(cfg_dict["bootstrap_reps"]), 200)

    return Stage2Config.from_mapping(cfg_dict)


def _to_numpy(val: Any, *, dtype: Any = np.float64) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy()
    else:
        arr = np.asarray(val)
    return np.ascontiguousarray(arr, dtype=dtype)


def _resolve_val2_bundle_path(fold_dir: Path) -> Path:
    for candidate in (fold_dir / "val2_predictions.pt", fold_dir / "val_2_predictions.pt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Neither val2_predictions.pt nor val_2_predictions.pt found in {fold_dir}"
    )


def _derive_sigma_h_from_bundle(
    bundle: Mapping[str, Any],
    q_hat: np.ndarray,
    *,
    quantiles: Sequence[float],
    sigma_floor: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract ``sigma_h [T, N, H]`` and optional ``sigma_panel`` from a Stage 1 prediction bundle."""
    t_len, n_assets, h_len, _ = q_hat.shape
    h_sqrt = np.sqrt(np.arange(1, h_len + 1, dtype=np.float64))

    sigma_panel: np.ndarray | None = None
    if bundle.get("sigma_panel") is not None:
        sp = _to_numpy(bundle["sigma_panel"], dtype=np.float64)
        if sp.shape in ((t_len, n_assets), (t_len, n_assets, h_len)):
            sigma_panel = np.maximum(np.where(np.isfinite(sp), sp, sigma_floor), sigma_floor)

    if bundle.get("sigma_h") is not None:
        sh = _to_numpy(bundle["sigma_h"], dtype=np.float64)
        if sh.shape == (t_len, n_assets, h_len):
            return np.maximum(np.where(np.isfinite(sh), sh, sigma_floor), sigma_floor), sigma_panel

    if sigma_panel is not None:
        if sigma_panel.ndim == 3:
            return sigma_panel.copy(), sigma_panel
        return np.ascontiguousarray(sigma_panel[:, :, None] * h_sqrt[None, None, :], dtype=np.float64), sigma_panel

    if bundle.get("sigma") is not None:
        sig_raw = _to_numpy(bundle["sigma"], dtype=np.float64)
        if sig_raw.shape == (t_len, n_assets, h_len):
            sh = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            return sh, sh
        if sig_raw.shape == (t_len, n_assets):
            base_2d = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            sh = np.ascontiguousarray(base_2d[:, :, None] * h_sqrt[None, None, :], dtype=np.float64)
            return sh, base_2d
        if sig_raw.shape == (t_len,):
            base_1d = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            sh = np.ascontiguousarray(base_1d[:, None, None] * np.ones((1, n_assets, 1)) * h_sqrt[None, None, :])
            return sh, None

    taus = np.asarray(tuple(float(q) for q in quantiles), dtype=np.float64)
    idx_25 = int(np.argmin(np.abs(taus - 0.25)))
    idx_75 = int(np.argmin(np.abs(taus - 0.75)))
    iqr = np.maximum(q_hat[:, :, :, idx_75] - q_hat[:, :, :, idx_25], 0.0)
    iqr_denom = max(float(stats.norm.ppf(0.75) - stats.norm.ppf(0.25)), 1e-6)
    sh_iqr = np.maximum(np.where(np.isfinite(iqr), iqr / iqr_denom, sigma_floor), sigma_floor)
    return np.ascontiguousarray(sh_iqr, dtype=np.float64), None


def _load_fold_inputs(
    fold_dir: Path,
    cfg: Stage2Config,
) -> dict[str, Any]:
    """Load ``val2_predictions.pt`` and ``test_predictions.pt`` from ``fold_dir`` into ``Stage1Output`` pairs."""
    val2_path = _resolve_val2_bundle_path(fold_dir)
    test_path = fold_dir / "test_predictions.pt"
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test_predictions.pt in {fold_dir}")

    val2_bundle = torch.load(val2_path, map_location="cpu", weights_only=False)
    test_bundle = torch.load(test_path, map_location="cpu", weights_only=False)
    if not isinstance(val2_bundle, Mapping) or not isinstance(test_bundle, Mapping):
        raise TypeError(f"Expected dict bundles in {fold_dir}")

    q_key_v2 = "preds" if "preds" in val2_bundle else "q_hat"
    q_key_te = "preds" if "preds" in test_bundle else "q_hat"
    if q_key_v2 not in val2_bundle or "targets" not in val2_bundle:
        raise KeyError(f"Bundle {val2_path} must contain 'preds' (or 'q_hat') and 'targets'")
    if q_key_te not in test_bundle or "targets" not in test_bundle:
        raise KeyError(f"Bundle {test_path} must contain 'preds' (or 'q_hat') and 'targets'")

    v2_q = _to_numpy(val2_bundle[q_key_v2], dtype=np.float64)
    te_q = _to_numpy(test_bundle[q_key_te], dtype=np.float64)
    v2_targets = _to_numpy(val2_bundle["targets"], dtype=np.float64)
    te_targets = _to_numpy(test_bundle["targets"], dtype=np.float64)

    if val2_bundle.get("quantiles") is not None:
        q_arr = _to_numpy(val2_bundle["quantiles"], dtype=np.float64).reshape(-1)
        quantiles: tuple[float, ...] = tuple(float(x) for x in q_arr)
    elif v2_q.shape[-1] == len(STAGE2_DEFAULT_QUANTILES):
        quantiles = STAGE2_DEFAULT_QUANTILES
    else:
        raise ValueError(
            f"Bundle {val2_path} has Q={v2_q.shape[-1]} without 'quantiles' key matching STAGE2_DEFAULT_QUANTILES"
        )

    v2_vm = (
        _to_numpy(val2_bundle["valid_mask"], dtype=bool)
        if val2_bundle.get("valid_mask") is not None
        else np.ones(v2_q.shape[:2], dtype=bool)
    )
    te_vm = (
        _to_numpy(test_bundle["valid_mask"], dtype=bool)
        if test_bundle.get("valid_mask") is not None
        else np.ones(te_q.shape[:2], dtype=bool)
    )

    v2_sig_h, v2_sig_panel = _derive_sigma_h_from_bundle(
        val2_bundle, v2_q, quantiles=quantiles, sigma_floor=cfg.sigma_floor
    )
    te_sig_h, te_sig_panel = _derive_sigma_h_from_bundle(
        test_bundle, te_q, quantiles=quantiles, sigma_floor=cfg.sigma_floor
    )
    if v2_sig_panel is None or te_sig_panel is None or v2_sig_panel.ndim != te_sig_panel.ndim:
        v2_sig_panel = None
        te_sig_panel = None

    v2_msg_raw = val2_bundle.get("msg_vol", val2_bundle.get("msg_vol_val2"))
    te_msg_raw = test_bundle.get("msg_vol", test_bundle.get("msg_vol_test"))
    v2_msg: np.ndarray | None = None
    te_msg: np.ndarray | None = None
    if v2_msg_raw is not None and te_msg_raw is not None:
        cand_v2 = _to_numpy(v2_msg_raw, dtype=np.float64)
        cand_te = _to_numpy(te_msg_raw, dtype=np.float64)
        if cand_v2.ndim == cand_te.ndim and cand_v2.shape[1:] == cand_te.shape[1:]:
            v2_msg = cand_v2
            te_msg = cand_te

    v2_h_raw = val2_bundle.get("h_repr")
    te_h_raw = test_bundle.get("h_repr")
    v2_h_repr: np.ndarray | None = None
    te_h_repr: np.ndarray | None = None
    if v2_h_raw is not None and te_h_raw is not None:
        ch_v2 = _to_numpy(v2_h_raw, dtype=np.float64)
        ch_te = _to_numpy(te_h_raw, dtype=np.float64)
        if ch_v2.ndim == 3 and ch_te.ndim == 3 and ch_v2.shape[1:] == ch_te.shape[1:]:
            v2_h_repr = ch_v2
            te_h_repr = ch_te

    val2_out = Stage1Output(
        q_hat=torch.from_numpy(v2_q),
        sigma_h=torch.from_numpy(v2_sig_h),
        valid_mask=torch.from_numpy(v2_vm),
    )
    test_out = Stage1Output(
        q_hat=torch.from_numpy(te_q),
        sigma_h=torch.from_numpy(te_sig_h),
        valid_mask=torch.from_numpy(te_vm),
    )
    return {
        "val2_out": val2_out,
        "test_out": test_out,
        "val2_targets": v2_targets,
        "test_targets": te_targets,
        "quantiles": quantiles,
        "val2_sigma_panel": v2_sig_panel,
        "test_sigma_panel": te_sig_panel,
        "val2_msg_vol": v2_msg,
        "test_msg_vol": te_msg,
        "val2_h_repr": v2_h_repr,
        "test_h_repr": te_h_repr,
    }


def _generate_synthetic_smoke_panel(
    cfg: Stage2Config,
    *,
    n_assets: int = 24,
    t_val2: int = 110,
    t_test: int = 60,
    horizon: int = 10,
) -> dict[str, Any]:
    """Generate a fast correlated multi-factor synthetic panel ``(N=24, T_val2=110, T_test=60, H=10, Q=15)``."""
    rng = np.random.default_rng(int(cfg.seed))
    quantiles = STAGE2_DEFAULT_QUANTILES
    q_len = len(quantiles)
    z_grid = np.asarray([float(stats.norm.ppf(q)) for q in quantiles], dtype=np.float64)

    t_total = t_val2 + t_test
    t_raw = t_total + horizon + 4
    n_true_factors = 3

    loadings = rng.normal(0.0, 0.55, size=(n_assets, n_true_factors))
    loadings[:, 0] = np.abs(loadings[:, 0]) + 0.45  # Positive market mode induces strong cross-asset correlation.
    idio_vol = rng.uniform(0.006, 0.020, size=(n_assets,))
    asset_drift = rng.normal(0.0002, 0.0004, size=(n_assets,))

    # Time-varying volatility regime + exogenous news volume shock series.
    regime_scale = np.ones(t_raw, dtype=np.float64)
    msg_vol_raw = np.zeros(t_raw, dtype=np.float64)
    for t in range(1, t_raw):
        shock = float(rng.normal(0.0, 0.12))
        regime_scale[t] = float(np.clip(0.92 * regime_scale[t - 1] + 0.08 * math.exp(shock), 0.70, 1.85))
        msg_vol_raw[t] = float(max(0.0, 1.5 * (regime_scale[t] - 1.0) + rng.normal(0.0, 0.35)))

    factors = rng.normal(0.0, 0.011, size=(t_raw, n_true_factors)) * regime_scale[:, None]
    eps = rng.normal(0.0, 1.0, size=(t_raw, n_assets)) * (idio_vol[None, :] * regime_scale[:, None])
    r_daily = asset_drift[None, :] + factors @ loadings.T + eps  # [T_raw, N]

    # Cumulative h-step log-return targets: targets[t, n, h-1] = sum_{s=0}^{h-1} r_daily[t + s, n].
    targets_all = np.zeros((t_total, n_assets, horizon), dtype=np.float64)
    for h_idx in range(horizon):
        if h_idx == 0:
            targets_all[:, :, 0] = r_daily[:t_total]
        else:
            targets_all[:, :, h_idx] = targets_all[:, :, h_idx - 1] + r_daily[h_idx : t_total + h_idx]

    # Strictly causal trailing EWMA daily volatility (uses only returns < t).
    ewma_var = np.zeros((t_total, n_assets), dtype=np.float64)
    base_var = np.sum(loadings * loadings, axis=1) * (0.011**2) + idio_vol * idio_vol
    cur_var = base_var.copy()
    lam_ewma = 0.94
    for t in range(t_total):
        if t > 0:
            prev_r = r_daily[t - 1]
            cur_var = lam_ewma * cur_var + (1.0 - lam_ewma) * (prev_r * prev_r)
        ewma_var[t] = np.maximum(cur_var, cfg.sigma_floor * cfg.sigma_floor)

    sig_1d = np.sqrt(ewma_var)  # [T_total, N]
    h_steps = np.arange(1, horizon + 1, dtype=np.float64)
    sigma_h_all = sig_1d[:, :, None] * np.sqrt(h_steps)[None, None, :]  # [T_total, N, H]

    # Strictly causal noisy point forecast (trailing 5-day momentum + shrunk drift, zero lookahead).
    trailing_mom = np.zeros((t_total, n_assets), dtype=np.float64)
    for t in range(1, t_total):
        win_start = max(0, t - 5)
        trailing_mom[t] = 0.12 * np.mean(r_daily[win_start:t], axis=0)
    mu_pred_all = (0.5 * asset_drift[None, :, None] + trailing_mom[:, :, None]) * h_steps[None, None, :]

    asym_skew = rng.uniform(0.90, 1.15, size=(1, n_assets, 1, 1))
    spread_offsets = sigma_h_all[:, :, :, None] * z_grid[None, None, None, :]
    spread_offsets = np.where(spread_offsets < 0.0, spread_offsets * asym_skew, spread_offsets / asym_skew)
    q_hat_all = np.ascontiguousarray(mu_pred_all[:, :, :, None] + spread_offsets, dtype=np.float64)
    valid_mask_all = np.ones((t_total, n_assets), dtype=bool)
    msg_vol_all = np.ascontiguousarray(msg_vol_raw[:t_total], dtype=np.float64)

    assert q_hat_all.shape == (t_total, n_assets, horizon, q_len)
    assert sigma_h_all.shape == (t_total, n_assets, horizon)
    assert targets_all.shape == (t_total, n_assets, horizon)

    val2_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat_all[:t_val2]),
        sigma_h=torch.from_numpy(sigma_h_all[:t_val2]),
        valid_mask=torch.from_numpy(valid_mask_all[:t_val2]),
    )
    test_out = Stage1Output(
        q_hat=torch.from_numpy(q_hat_all[t_val2:]),
        sigma_h=torch.from_numpy(sigma_h_all[t_val2:]),
        valid_mask=torch.from_numpy(valid_mask_all[t_val2:]),
    )
    return {
        "val2_out": val2_out,
        "test_out": test_out,
        "val2_targets": targets_all[:t_val2],
        "test_targets": targets_all[t_val2:],
        "quantiles": quantiles,
        "val2_sigma_panel": sigma_h_all[:t_val2],
        "test_sigma_panel": sigma_h_all[t_val2:],
        "val2_msg_vol": msg_vol_all[:t_val2],
        "test_msg_vol": msg_vol_all[t_val2:],
        "val2_h_repr": None,
        "test_h_repr": None,
    }


def _aggregate_fold_results(fold_results: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], dict[str, Any] | None]:
    """Aggregate ``calibration_ladder``, ``portfolios``, and ``lora_summary`` across one or more folds."""
    if len(fold_results) == 1:
        single = fold_results[0]
        return (
            dict(single["calibration_ladder"]),
            list(single["portfolios"]),
            dict(single["lora_summary"]) if single.get("lora_summary") is not None else None,
        )

    first_cal = fold_results[0]["calibration_ladder"]
    agg_cal: dict[str, dict[str, float]] = {}
    for cal_lvl, rec0 in first_cal.items():
        agg_cal[cal_lvl] = {
            metric_k: float(np.mean([fr["calibration_ladder"][cal_lvl][metric_k] for fr in fold_results]))
            for metric_k in rec0
        }

    first_ports: Sequence[Mapping[str, Any]] = fold_results[0]["portfolios"]
    port_maps = [
        {(str(p["strategy_name"]), float(p["cost_bps"])): p for p in fr["portfolios"]}
        for fr in fold_results
    ]
    str_keys = {"strategy_name", "cal_level", "mean_mode"}
    int_sum_keys = {"n_days", "n_rebalances"}
    exact_float_keys = {"cost_bps"}
    exact_int_keys = {"rebalance_every"}

    agg_ports: list[dict[str, Any]] = []
    for p0 in first_ports:
        lookup = (str(p0["strategy_name"]), float(p0["cost_bps"]))
        matched = [pm[lookup] for pm in port_maps if lookup in pm]
        merged: dict[str, Any] = {}
        for k, v0 in p0.items():
            if k in str_keys:
                merged[k] = str(v0)
            elif k in exact_int_keys:
                merged[k] = int(v0)
            elif k in exact_float_keys:
                merged[k] = float(v0)
            elif k in int_sum_keys:
                merged[k] = int(sum(int(m[k]) for m in matched))
            else:
                merged[k] = float(np.mean([float(m[k]) for m in matched]))
        agg_ports.append(merged)

    lora_list = [fr["lora_summary"] for fr in fold_results if fr.get("lora_summary") is not None]
    agg_lora: dict[str, Any] | None = None
    if lora_list:
        agg_lora = {}
        for k, v0 in lora_list[0].items():
            if isinstance(v0, bool):
                agg_lora[k] = bool(v0)
            elif isinstance(v0, int):
                agg_lora[k] = round(float(np.mean([float(lr[k]) for lr in lora_list])))
            else:
                agg_lora[k] = float(np.mean([float(lr[k]) for lr in lora_list]))

    return agg_cal, agg_ports, agg_lora


def _build_flat_summary_metrics(
    *,
    n_folds: int,
    cfg: Stage2Config,
    calibration_ladder: Mapping[str, Mapping[str, float]],
    portfolios: Sequence[Mapping[str, Any]],
    lora_summary: Mapping[str, Any] | None,
) -> dict[str, float | int | bool]:
    """Flatten Stage 2 report metrics into scalar primitives for ``summary.json``."""
    flat: dict[str, float | int | bool] = {
        "n_folds": int(n_folds),
        "rebalance_every": int(cfg.rebalance_every),
        "n_factors": int(cfg.n_factors),
        "enable_port5_lora": bool(cfg.enable_port5_lora),
    }

    for cal_lvl, cal_rec in calibration_ladder.items():
        ck = cal_lvl.lower().replace("-", "")
        flat[f"{ck}_joint_coverage"] = float(cal_rec["joint_coverage"])
        if "portfolio_bound_coverage" in cal_rec:
            flat[f"{ck}_portfolio_bound_coverage"] = float(cal_rec["portfolio_bound_coverage"])
        flat[f"{ck}_avg_radius"] = float(cal_rec["avg_radius"])

    for rec in portfolios:
        sk = str(rec["strategy_name"]).lower().replace("-", "")
        bps_tag = f"{round(float(rec['cost_bps']))}bps"
        prefix = f"{sk}_{bps_tag}"
        flat[f"{prefix}_net_sharpe"] = float(rec["net_sharpe"])
        flat[f"{prefix}_net_annual_return"] = float(rec["net_annual_return"])
        flat[f"{prefix}_net_annual_vol"] = float(rec["net_annual_vol"])
        flat[f"{prefix}_max_drawdown"] = float(rec["max_drawdown"])
        flat[f"{prefix}_cvar_5pct"] = float(rec["cvar_5pct"])
        flat[f"{prefix}_avg_turnover"] = float(rec["avg_one_way_turnover"])
        flat[f"{prefix}_joint_coverage"] = float(rec["joint_coverage"])
        flat[f"{prefix}_lw_pval_vs_ew"] = float(rec["lw_pval_vs_ew"])

    if lora_summary is not None:
        flat["lora_grad_norm_step0"] = float(lora_summary["grad_norm_step0"])
        flat["lora_initial_loss"] = float(lora_summary["initial_loss"])
        flat["lora_final_loss"] = float(lora_summary["final_loss"])
        flat["lora_delta_w_fro_norm"] = float(lora_summary["delta_w_fro_norm"])

    return flat


def _write_json_atomic(target: Path, payload: Mapping[str, Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}-", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for Stage 2 SOCP backtest CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    run_id = str(args.run_id).strip()
    runs_dir = Path(args.runs_dir)

    summary_written = False
    try:
        cfg = _load_stage2_config(args)
        fold_dirs = list(args.fold_dirs) if args.fold_dirs else []
        if not args.synthetic_smoke and not fold_dirs:
            raise ValueError("Specify either --synthetic-smoke or one or more --fold-dirs")
        if args.synthetic_smoke and fold_dirs:
            raise ValueError("Specify either --synthetic-smoke or --fold-dirs, not both")

        fold_reports: dict[str, dict[str, Any]] = {}
        ordered_results: list[dict[str, Any]] = []

        if args.synthetic_smoke:
            mode_label = "synthetic_smoke"
            synth_inputs = _generate_synthetic_smoke_panel(
                cfg,
                n_assets=24,
                t_val2=110,
                t_test=60,
                horizon=cfg.horizon,
            )
            res = run_stage2_ablation_backtest(
                synth_inputs["val2_out"],
                synth_inputs["test_out"],
                val2_targets=synth_inputs["val2_targets"],
                test_targets=synth_inputs["test_targets"],
                cfg=cfg,
                quantiles=synth_inputs["quantiles"],
                val2_sigma_panel=synth_inputs["val2_sigma_panel"],
                test_sigma_panel=synth_inputs["test_sigma_panel"],
                val2_msg_vol=synth_inputs["val2_msg_vol"],
                test_msg_vol=synth_inputs["test_msg_vol"],
                val2_h_repr=synth_inputs["val2_h_repr"],
                test_h_repr=synth_inputs["test_h_repr"],
            )
            fold_reports["synthetic_fold_1"] = res
            ordered_results.append(res)
        else:
            mode_label = "fold_dirs"
            for idx, fold_dir in enumerate(fold_dirs, start=1):
                fold_inputs = _load_fold_inputs(Path(fold_dir), cfg)
                res = run_stage2_ablation_backtest(
                    fold_inputs["val2_out"],
                    fold_inputs["test_out"],
                    val2_targets=fold_inputs["val2_targets"],
                    test_targets=fold_inputs["test_targets"],
                    cfg=cfg,
                    quantiles=fold_inputs["quantiles"],
                    val2_sigma_panel=fold_inputs["val2_sigma_panel"],
                    test_sigma_panel=fold_inputs["test_sigma_panel"],
                    val2_msg_vol=fold_inputs["val2_msg_vol"],
                    test_msg_vol=fold_inputs["test_msg_vol"],
                    val2_h_repr=fold_inputs["val2_h_repr"],
                    test_h_repr=fold_inputs["test_h_repr"],
                )
                fold_key = f"fold_{idx}_{Path(fold_dir).name}"
                fold_reports[fold_key] = res
                ordered_results.append(res)

        agg_cal, agg_ports, agg_lora = _aggregate_fold_results(ordered_results)
        report_payload: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode_label,
            "n_folds": len(ordered_results),
            "config": cfg.to_dict(),
            "calibration_ladder": agg_cal,
            "portfolios": agg_ports,
            "lora_summary": agg_lora,
            "folds": fold_reports,
        }

        run_dir = runs_dir / run_id
        report_path = _write_json_atomic(run_dir / "stage2_report.json", report_payload)

        flat_metrics = _build_flat_summary_metrics(
            n_folds=len(ordered_results),
            cfg=cfg,
            calibration_ladder=agg_cal,
            portfolios=agg_ports,
            lora_summary=agg_lora,
        )
        summary_path = write_run_summary(
            run_id,
            flat_metrics,
            status="ok",
            nan_detected=False,
            runs_dir=runs_dir,
        )
        summary_written = True

        log.info(
            "Stage 2 SOCP backtest complete: run_id=%s mode=%s folds=%d portfolios=%d report=%s summary=%s",
            run_id,
            mode_label,
            len(ordered_results),
            len(agg_ports),
            report_path,
            summary_path,
        )
        return 0
    except Exception as exc:
        if not summary_written:
            try:
                write_run_summary(
                    run_id,
                    {},
                    status=classify_exception_status(exc),
                    runs_dir=runs_dir,
                )
            except (OSError, ValueError, TypeError) as summary_exc:
                log.warning("Could not write failure summary.json: %s", summary_exc)
        log.exception("Stage 2 SOCP backtest failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
