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
    RADIUS_MODES,
    RISK_SCALE_SOURCES,
    STAGE2_DEFAULT_QUANTILES,
    Stage2Config,
    compute_quantile_spread_scale,
    run_stage2_ablation_backtest,
    stitch_multifold_backtest_summaries,
)
from src.utils.run_summary import classify_exception_status, write_run_summary

log = logging.getLogger("run_stage2_socp")

_DEFAULT_CONFIG_PATH = Path("configs/stage2/default.yaml")
_DEFAULT_300_UNIVERSE_PATH = Path("Data/FNSPID/cache/paper_clean_300_universe.json")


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
        "--risk-scale-source",
        choices=RISK_SCALE_SOURCES,
        default=None,
        help="Override conditional risk scale source ('quantile_spread', 'sigma_h', or 'sigma_panel').",
    )
    parser.add_argument(
        "--scale-ewma-lambda",
        type=float,
        default=None,
        help="Override causal EWMA smoothing factor lambda in [0, 1) for Stage 2 conditional risk scale.",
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
        "--universe-json",
        type=Path,
        default=None,
        help="Path to universe JSON file ({'tickers': [...]} or [...]) mapping asset indices to symbols.",
    )
    parser.add_argument(
        "--exclude-tickers",
        type=str,
        nargs="*",
        default=None,
        help="Non-equity or restricted tickers to mask out across Val-2 and Test (space- or comma-separated).",
    )
    parser.add_argument(
        "--w-max",
        type=float,
        default=None,
        help="Override per-asset simplex concentration cap w_max in (0, 1] for Stage 2 portfolios.",
    )
    parser.add_argument(
        "--tau-risk",
        type=float,
        default=None,
        help="Override conformal worst-case loss budget tau_risk (and projected_tau_risk) for Leverage Dial.",
    )
    parser.add_argument(
        "--risk-free-annual",
        type=float,
        default=None,
        help="Override annualized risk-free rate applied to Leverage Dial cash reserves and excess Sharpe.",
    )
    parser.add_argument(
        "--radius-mode",
        choices=RADIUS_MODES,
        default=None,
        help="Override conformal radius mode ('projected_1d' or 'joint').",
    )
    parser.add_argument(
        "--enable-port5-lora",
        action="store_true",
        help="Enable Port-5 detached-radius Val-2 LoRA adaptation and post-adaptation recalibration.",
    )
    parser.add_argument(
        "--include-port4-decomp",
        action="store_true",
        help="Include Port-3b_funnel and Port-3c_funnel_cal5 single-factor decomposition steps.",
    )
    parser.add_argument(
        "--enable-lora-all-cals",
        action="store_true",
        help="Evaluate Val-2 detached-radius LoRA across Cal-0, Cal-3, Cal-4, Cal-5 for single-horizon (Port-0..3) and trajectory-funnel (Port-4/5) portfolios.",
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
    if args.risk_scale_source is not None:
        cfg_dict["risk_scale_source"] = str(args.risk_scale_source)
    if getattr(args, "scale_ewma_lambda", None) is not None:
        cfg_dict["scale_ewma_lambda"] = float(args.scale_ewma_lambda)
    if args.mu_shrink_c is not None:
        cfg_dict["mu_shrink_c"] = float(args.mu_shrink_c)
    if args.n_factors is not None:
        cfg_dict["n_factors"] = int(args.n_factors)
    if getattr(args, "w_max", None) is not None:
        cfg_dict["w_max"] = float(args.w_max)
    if getattr(args, "tau_risk", None) is not None:
        cfg_dict["tau_risk"] = float(args.tau_risk)
        cfg_dict["projected_tau_risk"] = float(args.tau_risk)
    if getattr(args, "risk_free_annual", None) is not None:
        cfg_dict["risk_free_annual"] = float(args.risk_free_annual)
    if getattr(args, "radius_mode", None) is not None:
        cfg_dict["radius_mode"] = str(args.radius_mode)
    if bool(args.enable_port5_lora):
        cfg_dict["enable_port5_lora"] = True
    if bool(getattr(args, "include_port4_decomp", False)):
        cfg_dict["include_port4_decomp"] = True
    if bool(getattr(args, "enable_lora_all_cals", False)):
        cfg_dict["enable_lora_all_cals"] = True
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
    alpha: float = 0.10,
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

    if bundle.get("sigma") is not None:
        sig_raw = _to_numpy(bundle["sigma"], dtype=np.float64)
        if sig_raw.shape == (t_len, n_assets, h_len):
            sh = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            return sh, sigma_panel if sigma_panel is not None else sh
        if sig_raw.shape == (t_len, n_assets):
            base_2d = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            sh = np.ascontiguousarray(base_2d[:, :, None] * h_sqrt[None, None, :], dtype=np.float64)
            return sh, sigma_panel if sigma_panel is not None else base_2d
        if sig_raw.shape == (t_len,):
            base_1d = np.maximum(np.where(np.isfinite(sig_raw), sig_raw, sigma_floor), sigma_floor)
            sh = np.ascontiguousarray(base_1d[:, None, None] * np.ones((1, n_assets, 1)) * h_sqrt[None, None, :])
            return sh, sigma_panel

    sh_spread = compute_quantile_spread_scale(
        q_hat,
        quantiles=quantiles,
        alpha=alpha,
        sigma_floor=sigma_floor,
    )
    return sh_spread, sigma_panel


def _parse_exclude_tickers(raw_tokens: Sequence[str] | None) -> list[str]:
    """Parse space- or comma-separated ``--exclude-tickers`` tokens into unique uppercase ticker symbols."""
    if not raw_tokens:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for token in raw_tokens:
        for part in str(token).split(","):
            sym = part.strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                ordered.append(sym)
    return ordered


def _extract_ticker_sequence(raw_tickers: Any, *, source_desc: str) -> list[str]:
    if isinstance(raw_tickers, np.ndarray):
        items = raw_tickers.reshape(-1).tolist()
    elif not isinstance(raw_tickers, (str, bytes)) and isinstance(raw_tickers, Sequence):
        items = list(raw_tickers)
    else:
        raise TypeError(f"Expected sequence of ticker symbols in {source_desc}, got {type(raw_tickers).__name__}")
    return [str(sym).strip().upper() for sym in items]


def _load_tickers_from_universe_json(universe_path: Path) -> list[str]:
    if not universe_path.is_file():
        raise FileNotFoundError(f"Universe JSON file not found: {universe_path}")
    payload = json.loads(universe_path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        if "tickers" not in payload:
            raise ValueError(f"Universe JSON mapping in {universe_path} must contain a 'tickers' key")
        return _extract_ticker_sequence(payload["tickers"], source_desc=str(universe_path))
    if isinstance(payload, list):
        return _extract_ticker_sequence(payload, source_desc=str(universe_path))
    raise TypeError(
        f"Universe JSON in {universe_path} must be a JSON list or mapping with 'tickers', got {type(payload).__name__}"
    )


def _resolve_ticker_exclusions(
    *,
    n_assets: int,
    exclude_tickers: Sequence[str],
    val2_bundle: Mapping[str, Any] | None = None,
    test_bundle: Mapping[str, Any] | None = None,
    universe_json: Path | None = None,
) -> tuple[list[str], list[int]]:
    """Resolve uppercase ``exclude_tickers`` to sorted/ordered ``(symbols, indices)`` against the universe."""
    requested = _parse_exclude_tickers(exclude_tickers)
    if not requested:
        return [], []

    tickers: list[str] | None = None
    v2_raw = val2_bundle.get("tickers") if val2_bundle is not None else None
    te_raw = test_bundle.get("tickers") if test_bundle is not None else None
    if v2_raw is not None or te_raw is not None:
        v2_list = _extract_ticker_sequence(v2_raw, source_desc="val2_bundle['tickers']") if v2_raw is not None else None
        te_list = _extract_ticker_sequence(te_raw, source_desc="test_bundle['tickers']") if te_raw is not None else None
        if v2_list is not None and te_list is not None and v2_list != te_list:
            raise ValueError("val2_bundle['tickers'] and test_bundle['tickers'] do not match")
        tickers = v2_list if v2_list is not None else te_list
    elif universe_json is not None:
        tickers = _load_tickers_from_universe_json(Path(universe_json))
    elif n_assets == 300 and _DEFAULT_300_UNIVERSE_PATH.is_file():
        tickers = _load_tickers_from_universe_json(_DEFAULT_300_UNIVERSE_PATH)
    else:
        raise ValueError(
            f"Cannot resolve --exclude-tickers={requested} for n_assets={n_assets}: "
            "prediction bundle lacks 'tickers' and no --universe-json was provided."
        )

    assert tickers is not None
    if len(tickers) != n_assets:
        raise ValueError(
            f"Universe ticker count ({len(tickers)}) does not match prediction bundle n_assets ({n_assets})"
        )

    sym_to_idx: dict[str, int] = {}
    for idx, sym in enumerate(tickers):
        if sym not in sym_to_idx:
            sym_to_idx[sym] = idx

    missing = [sym for sym in requested if sym not in sym_to_idx]
    if missing:
        raise ValueError(f"Requested --exclude-tickers not found in Stage 2 universe (n_assets={n_assets}): {missing}")

    excl_indices = [sym_to_idx[sym] for sym in requested]
    if len(set(excl_indices)) >= n_assets:
        raise ValueError("Cannot exclude all assets from the Stage 2 universe")
    return list(requested), excl_indices


def _load_fold_inputs(
    fold_dir: Path,
    cfg: Stage2Config,
    *,
    exclude_tickers: Sequence[str] | None = None,
    universe_json: Path | None = None,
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
    if v2_q.shape[1] != te_q.shape[1]:
        raise ValueError(f"Val-2 and Test n_assets mismatch in {fold_dir}: {v2_q.shape[1]} vs {te_q.shape[1]}")

    excl_syms, excl_idx = _resolve_ticker_exclusions(
        n_assets=int(v2_q.shape[1]),
        exclude_tickers=exclude_tickers or (),
        val2_bundle=val2_bundle,
        test_bundle=test_bundle,
        universe_json=universe_json,
    )
    if excl_idx:
        v2_vm = v2_vm.copy()
        te_vm = te_vm.copy()
        v2_vm[:, excl_idx] = False
        te_vm[:, excl_idx] = False

    v2_sig_h, v2_sig_panel = _derive_sigma_h_from_bundle(
        val2_bundle, v2_q, quantiles=quantiles, alpha=cfg.alpha, sigma_floor=cfg.sigma_floor
    )
    te_sig_h, te_sig_panel = _derive_sigma_h_from_bundle(
        test_bundle, te_q, quantiles=quantiles, alpha=cfg.alpha, sigma_floor=cfg.sigma_floor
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
        "excluded_tickers": excl_syms,
        "excluded_ticker_indices": excl_idx,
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


_INTERNAL_STITCH_KEYS: frozenset[str] = frozenset(
    {"_stitch_payload", "daily_paths", "calibration_accum", "terminal_state"}
)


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
        "scale_ewma_lambda": float(cfg.scale_ewma_lambda),
        "enable_port5_lora": bool(cfg.enable_port5_lora),
        "include_port4_decomp": bool(cfg.include_port4_decomp),
        "enable_lora_all_cals": bool(cfg.enable_lora_all_cals),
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
        flat[f"{prefix}_avg_n_eff"] = float(rec["avg_n_eff"])
        flat[f"{prefix}_avg_leverage_c"] = float(rec["avg_leverage_c"])
        flat[f"{prefix}_joint_coverage"] = float(rec["joint_coverage"])
        flat[f"{prefix}_portfolio_bound_coverage"] = float(rec["portfolio_bound_coverage"])
        flat[f"{prefix}_lw_pval_vs_ew"] = float(rec["lw_pval_vs_ew"])
        flat[f"{prefix}_lw_pval_vs_lw_minvar"] = float(rec["lw_pval_vs_lw_minvar"])
        flat[f"{prefix}_lw_pval_vs_lw_minvar_capped"] = float(rec.get("lw_pval_vs_lw_minvar_capped", 1.0))

    if lora_summary is not None:
        flat["lora_grad_norm_step0"] = float(lora_summary["grad_norm_step0"])
        flat["lora_initial_loss"] = float(lora_summary["initial_loss"])
        flat["lora_final_loss"] = float(lora_summary["final_loss"])
        flat["lora_delta_w_fro_norm"] = float(lora_summary["delta_w_fro_norm"])
        if "n_steps" in lora_summary:
            flat["lora_n_steps"] = int(lora_summary["n_steps"])
        if "n_factor_active_steps" in lora_summary:
            flat["lora_n_factor_active_steps"] = int(lora_summary["n_factor_active_steps"])
        if "mean_b_std_fro_norm" in lora_summary:
            flat["lora_mean_b_std_fro_norm"] = float(lora_summary["mean_b_std_fro_norm"])
        single_lora = lora_summary.get("single_horizon_lora_summary")
        if isinstance(single_lora, Mapping):
            flat["single_lora_grad_norm_step0"] = float(single_lora["grad_norm_step0"])
            flat["single_lora_initial_loss"] = float(single_lora["initial_loss"])
            flat["single_lora_final_loss"] = float(single_lora["final_loss"])
            flat["single_lora_delta_w_fro_norm"] = float(single_lora["delta_w_fro_norm"])
            if "n_steps" in single_lora:
                flat["single_lora_n_steps"] = int(single_lora["n_steps"])
            if "n_factor_active_steps" in single_lora:
                flat["single_lora_n_factor_active_steps"] = int(single_lora["n_factor_active_steps"])
            if "mean_b_std_fro_norm" in single_lora:
                flat["single_lora_mean_b_std_fro_norm"] = float(single_lora["mean_b_std_fro_norm"])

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
        exclude_list = _parse_exclude_tickers(args.exclude_tickers)
        resolved_excluded_tickers: list[str] = []
        resolved_excluded_indices: list[int] = []

        if args.synthetic_smoke:
            mode_label = "synthetic_smoke"
            synth_inputs = _generate_synthetic_smoke_panel(
                cfg,
                n_assets=24,
                t_val2=110,
                t_test=60,
                horizon=cfg.horizon,
            )
            if exclude_list:
                resolved_excluded_tickers, resolved_excluded_indices = _resolve_ticker_exclusions(
                    n_assets=int(synth_inputs["val2_out"].q_hat.shape[1]),
                    exclude_tickers=exclude_list,
                    universe_json=args.universe_json,
                )
                log.info(
                    "Excluding %d tickers from Stage 2 universe: %s",
                    len(resolved_excluded_tickers),
                    ", ".join(
                        f"{sym} (idx={idx})"
                        for sym, idx in zip(resolved_excluded_tickers, resolved_excluded_indices, strict=True)
                    ),
                )
                v2_vm_s = _to_numpy(synth_inputs["val2_out"].valid_mask, dtype=bool).copy()
                te_vm_s = _to_numpy(synth_inputs["test_out"].valid_mask, dtype=bool).copy()
                v2_vm_s[:, resolved_excluded_indices] = False
                te_vm_s[:, resolved_excluded_indices] = False
                synth_inputs["val2_out"] = Stage1Output(
                    q_hat=synth_inputs["val2_out"].q_hat,
                    sigma_h=synth_inputs["val2_out"].sigma_h,
                    valid_mask=torch.from_numpy(v2_vm_s),
                    diagnostics=dict(synth_inputs["val2_out"].diagnostics),
                )
                synth_inputs["test_out"] = Stage1Output(
                    q_hat=synth_inputs["test_out"].q_hat,
                    sigma_h=synth_inputs["test_out"].sigma_h,
                    valid_mask=torch.from_numpy(te_vm_s),
                    diagnostics=dict(synth_inputs["test_out"].diagnostics),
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
            fold_reports["synthetic_fold_1"] = {
                k: v for k, v in res.items() if k not in _INTERNAL_STITCH_KEYS
            }
            ordered_results.append(res)
        else:
            mode_label = "fold_dirs"
            carry_state: Mapping[str, Any] | None = None
            for idx, fold_dir in enumerate(fold_dirs, start=1):
                fold_inputs = _load_fold_inputs(
                    Path(fold_dir),
                    cfg,
                    exclude_tickers=exclude_list,
                    universe_json=args.universe_json,
                )
                fold_excl_syms = list(fold_inputs["excluded_tickers"])
                fold_excl_idx = list(fold_inputs["excluded_ticker_indices"])
                if idx == 1:
                    resolved_excluded_tickers = fold_excl_syms
                    resolved_excluded_indices = fold_excl_idx
                    if resolved_excluded_tickers:
                        log.info(
                            "Excluding %d tickers from Stage 2 universe: %s",
                            len(resolved_excluded_tickers),
                            ", ".join(
                                f"{sym} (idx={i})"
                                for sym, i in zip(resolved_excluded_tickers, resolved_excluded_indices, strict=True)
                            ),
                        )
                elif (fold_excl_syms, fold_excl_idx) != (resolved_excluded_tickers, resolved_excluded_indices):
                    raise ValueError(
                        f"Inconsistent ticker exclusions across folds: fold 1 resolved "
                        f"{list(zip(resolved_excluded_tickers, resolved_excluded_indices, strict=True))} vs "
                        f"fold {idx} ({fold_dir}) {list(zip(fold_excl_syms, fold_excl_idx, strict=True))}"
                    )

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
                    initial_state=carry_state,
                    return_daily_paths=True,
                )
                carry_state = res["terminal_state"]
                fold_key = f"fold_{idx}_{Path(fold_dir).name}"
                fold_reports[fold_key] = {
                    k: v for k, v in res.items() if k not in _INTERNAL_STITCH_KEYS
                }
                ordered_results.append(res)

        agg_cal, agg_ports, agg_lora = stitch_multifold_backtest_summaries(ordered_results, cfg=cfg)
        report_payload: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode_label,
            "n_folds": len(ordered_results),
            "config": cfg.to_dict(),
            "excluded_tickers": resolved_excluded_tickers,
            "excluded_ticker_indices": resolved_excluded_indices,
            "calibration_ladder": agg_cal,
            "portfolios": agg_ports,
            "lora_summary": agg_lora,
            "folds": fold_reports,
        }
        if isinstance(agg_lora, Mapping) and "single_horizon_lora_summary" in agg_lora:
            report_payload["single_horizon_lora_summary"] = agg_lora["single_horizon_lora_summary"]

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
