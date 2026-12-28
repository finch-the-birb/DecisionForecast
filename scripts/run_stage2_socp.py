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
from src.stage2.backtest import (
    get_default_tbill_rf_daily,
    load_rf_daily_csv,
    resolve_delisting_haircut_map,
)
from src.stage2.contracts import LORA_FIT_SPLITS, SCALE_FILTER_MODES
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
        help=(
            "Override conditional risk scale source "
            "('quantile_spread', 'sigma_h', 'sigma_panel', 'downside_es', or 'asymmetric_downside_blend')."
        ),
    )
    parser.add_argument(
        "--downside-es-eta",
        type=float,
        default=None,
        help="Blend weight eta in [0, 1] for asymmetric_downside_blend (eta * sigma_down + (1 - eta) * sigma_sym).",
    )
    parser.add_argument(
        "--downside-es-alpha",
        type=float,
        default=None,
        help="Left-tail ES alpha in (0, 0.5) for downside_es / asymmetric_downside_blend (default: 0.05).",
    )
    parser.add_argument(
        "--scale-filter-mode",
        choices=SCALE_FILTER_MODES,
        default=None,
        help="Temporal filter mode for Stage 2 conditional risk scale ('ewma' or 'event_gated_ewma').",
    )
    parser.add_argument(
        "--scale-ewma-lambda",
        type=float,
        default=None,
        help="Override causal EWMA smoothing factor lambda in [0, 1) for Stage 2 conditional risk scale.",
    )
    parser.add_argument(
        "--jump-gate-lambda-max",
        type=float,
        default=None,
        help="Quiet-regime decay lambda_max in [0, 1) for event_gated_ewma (default: 0.90).",
    )
    parser.add_argument(
        "--jump-gate-lambda-min",
        type=float,
        default=None,
        help="Shock-regime decay floor lambda_min in [0, 1) for event_gated_ewma (default: 0.15).",
    )
    parser.add_argument(
        "--jump-gate-kappa",
        type=float,
        default=None,
        help="Jump-gate sensitivity kappa >= 0 for event_gated_ewma (default: 3.0).",
    )
    parser.add_argument(
        "--jump-gate-delta0",
        type=float,
        default=None,
        help="Log-symmetric jump deadband delta0 >= 0 for event_gated_ewma (default: 0.25).",
    )
    parser.add_argument(
        "--jump-gate-news-boost",
        type=float,
        default=None,
        help="Additive news jump boost >= 0 when msg_count > 0 and |log(sigma_raw/sigma_prev)| > delta0 (default: 0.50).",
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
        "--execution-lag-bars",
        type=int,
        choices=(0, 1),
        default=None,
        help="Execution lag in trading bars (0=same-bar T+0, 1=live-implementable T+1 close execution).",
    )
    parser.add_argument(
        "--rf-daily-csv",
        type=Path,
        default=None,
        help="Path to daily 3M T-bill CSV (supports rf_daily, rf, or FRED DGS3MO columns).",
    )
    parser.add_argument(
        "--use-default-tbill-rf",
        action="store_true",
        help="Use built-in approximate 2021-2023 US 3M T-bill (FRED DGS3MO) daily rate curve.",
    )
    parser.add_argument(
        "--exit-taxonomy-json",
        type=Path,
        default=None,
        help="Path to JSON mapping ticker symbols to exit causes/exchanges or explicit delisting haircuts.",
    )
    parser.add_argument(
        "--delisting-haircut",
        type=float,
        default=None,
        help="Default scalar terminal delisting haircut in [-1, 0] for permanently untradable transitions.",
    )
    parser.add_argument(
        "--lora-fit-split",
        choices=LORA_FIT_SPLITS,
        default=None,
        help="Split used to fit detached-radius LoRA ('val1' or 'val2').",
    )
    parser.add_argument(
        "--lora-lambda-real",
        type=float,
        default=None,
        help="Fisher-consistent 1-homogeneous realized-risk shrinkage weight lambda_real in [0, 1].",
    )
    parser.add_argument(
        "--use-radius-pid",
        action="store_true",
        help="Enable residue-class Delayed Radius-Space Conformal PID for 1D projected calibration.",
    )
    parser.add_argument(
        "--radius-pid-lr",
        type=float,
        default=None,
        help="Step size eta_PID > 0 for Delayed Radius-Space Conformal PID.",
    )
    parser.add_argument(
        "--use-ito-drift",
        action="store_true",
        help="Apply Ito +0.5*sigma^2 log-to-simple drift correction in shrunk_mu mode.",
    )
    parser.add_argument(
        "--include-trailing-mtm",
        action="store_true",
        help="Include H-1 trailing late-December daily returns per fold for continuous 752-day OOS MTM.",
    )
    parser.add_argument(
        "--calendar-gap-bars",
        type=int,
        default=None,
        help="Optional explicit calendar gap between Val-2 and Test when embargo_predictions.pt is absent.",
    )
    parser.add_argument(
        "--nested-val2-select",
        action="store_true",
        help="Select (rebalance_every, scale_ewma_lambda, n_factors) strictly on inner Val-2 split per fold.",
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=None,
        help="Override circular block bootstrap replications for LW and Romano-Wolf tests.",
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
    if getattr(args, "downside_es_eta", None) is not None:
        cfg_dict["downside_es_eta"] = float(args.downside_es_eta)
    if getattr(args, "downside_es_alpha", None) is not None:
        cfg_dict["downside_es_alpha"] = float(args.downside_es_alpha)
    if getattr(args, "scale_filter_mode", None) is not None:
        cfg_dict["scale_filter_mode"] = str(args.scale_filter_mode)
    if getattr(args, "scale_ewma_lambda", None) is not None:
        cfg_dict["scale_ewma_lambda"] = float(args.scale_ewma_lambda)
    if getattr(args, "jump_gate_lambda_max", None) is not None:
        cfg_dict["jump_gate_lambda_max"] = float(args.jump_gate_lambda_max)
    if getattr(args, "jump_gate_lambda_min", None) is not None:
        cfg_dict["jump_gate_lambda_min"] = float(args.jump_gate_lambda_min)
    if getattr(args, "jump_gate_kappa", None) is not None:
        cfg_dict["jump_gate_kappa"] = float(args.jump_gate_kappa)
    if getattr(args, "jump_gate_delta0", None) is not None:
        cfg_dict["jump_gate_delta0"] = float(args.jump_gate_delta0)
    if getattr(args, "jump_gate_news_boost", None) is not None:
        cfg_dict["jump_gate_news_boost"] = float(args.jump_gate_news_boost)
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
    if getattr(args, "execution_lag_bars", None) is not None:
        cfg_dict["execution_lag_bars"] = int(args.execution_lag_bars)
    if getattr(args, "delisting_haircut", None) is not None:
        cfg_dict["delisting_haircut"] = float(args.delisting_haircut)
    if getattr(args, "lora_fit_split", None) is not None:
        cfg_dict["lora_fit_split"] = str(args.lora_fit_split)
    if getattr(args, "lora_lambda_real", None) is not None:
        cfg_dict["lora_lambda_real"] = float(args.lora_lambda_real)
    if bool(getattr(args, "use_radius_pid", False)):
        cfg_dict["use_radius_pid"] = True
    if getattr(args, "radius_pid_lr", None) is not None:
        cfg_dict["radius_pid_lr"] = float(args.radius_pid_lr)
    if bool(getattr(args, "use_ito_drift", False)):
        cfg_dict["use_ito_drift"] = True
    if getattr(args, "bootstrap_reps", None) is not None:
        cfg_dict["bootstrap_reps"] = int(args.bootstrap_reps)
    if bool(args.synthetic_smoke) and cfg_path == _DEFAULT_CONFIG_PATH:
        cfg_dict["lora_epochs"] = min(int(cfg_dict["lora_epochs"]), 2)
        cfg_dict["solver_max_iter"] = min(int(cfg_dict["solver_max_iter"]), 80)
        if getattr(args, "bootstrap_reps", None) is None:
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


def _resolve_optional_bundle_path(fold_dir: Path, candidates: Sequence[str]) -> Path | None:
    for name in candidates:
        p = fold_dir / name
        if p.is_file():
            return p
    return None


def _extract_bundle_date_idx(bundle: Mapping[str, Any], expected_len: int) -> np.ndarray | None:
    for key in ("date_idx", "end_idx", "origin_idx"):
        raw = bundle.get(key)
        if raw is not None:
            arr = _to_numpy(raw, dtype=np.int64).reshape(-1)
            if arr.shape == (expected_len,):
                return arr
    return None


def _extract_bundle_dates(bundle: Mapping[str, Any], expected_len: int) -> list[str] | None:
    raw = bundle.get("dates")
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        items = raw.reshape(-1).tolist()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = list(raw)
    else:
        return None
    if len(items) == expected_len:
        return [str(x).strip()[:10] for x in items]
    return None


def _extract_bundle_msg_count(bundle: Mapping[str, Any], expected_shape: tuple[int, int]) -> np.ndarray | None:
    """Extract optional per-ticker ``msg_count`` or ``day_has_news`` ``[T, N]`` from a Stage 1 bundle."""
    for key in ("msg_count", "day_has_news"):
        raw = bundle.get(key)
        if raw is None:
            continue
        arr = _to_numpy(raw, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        if arr.shape == expected_shape:
            return np.ascontiguousarray(arr, dtype=np.float64)
    return None


def _extract_bundle_target_valid_mask(
    bundle: Mapping[str, Any],
    targets: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray | None:
    """Extract optional ``target_valid_mask`` (3D ``[T, N, H]`` or 2D ``[T, N]``) from a Stage 1 bundle."""
    raw = bundle.get("target_valid_mask")
    if raw is None:
        return None
    tvm = _to_numpy(raw, dtype=bool)
    if tvm.shape == targets.shape or tvm.shape == valid_mask.shape:
        return np.ascontiguousarray(tvm, dtype=bool)
    return None


def _load_optional_split_bundle(
    path: Path | None,
    *,
    quantiles: Sequence[float],
    cfg: Stage2Config,
    n_assets: int,
    excl_idx: Sequence[int],
) -> dict[str, Any] | None:
    if path is None:
        return None
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(bundle, Mapping):
        return None
    q_key = "preds" if "preds" in bundle else "q_hat"
    if q_key not in bundle or "targets" not in bundle:
        return None
    q_arr = _to_numpy(bundle[q_key], dtype=np.float64)
    y_arr = _to_numpy(bundle["targets"], dtype=np.float64)
    if q_arr.ndim != 4 or q_arr.shape[1] != n_assets:
        raise ValueError(f"Optional bundle {path} shape mismatch: {q_arr.shape} vs n_assets={n_assets}")
    t_len = int(q_arr.shape[0])
    vm = (
        _to_numpy(bundle["valid_mask"], dtype=bool)
        if bundle.get("valid_mask") is not None
        else np.ones((t_len, n_assets), dtype=bool)
    )
    if excl_idx:
        vm = vm.copy()
        vm[:, list(excl_idx)] = False
    sig_h, sig_panel = _derive_sigma_h_from_bundle(
        bundle, q_arr, quantiles=quantiles, alpha=cfg.alpha, sigma_floor=cfg.sigma_floor
    )
    msg_raw = bundle.get("msg_vol")
    msg_vol = _to_numpy(msg_raw, dtype=np.float64) if msg_raw is not None else None
    msg_count = _extract_bundle_msg_count(bundle, (t_len, n_assets))
    h_raw = bundle.get("h_repr")
    h_repr = _to_numpy(h_raw, dtype=np.float64) if h_raw is not None else None
    return {
        "out": Stage1Output(
            q_hat=torch.from_numpy(q_arr),
            sigma_h=torch.from_numpy(sig_h),
            valid_mask=torch.from_numpy(vm),
        ),
        "targets": y_arr,
        "valid_mask": vm,
        "target_valid_mask": _extract_bundle_target_valid_mask(bundle, y_arr, vm),
        "sigma_panel": sig_panel,
        "msg_vol": msg_vol,
        "msg_count": msg_count,
        "h_repr": h_repr,
        "date_idx": _extract_bundle_date_idx(bundle, t_len),
    }


def _load_fold_inputs(
    fold_dir: Path,
    cfg: Stage2Config,
    *,
    exclude_tickers: Sequence[str] | None = None,
    universe_json: Path | None = None,
) -> dict[str, Any]:
    """Load ``val2_predictions.pt``, ``test_predictions.pt``, and optional ``val1``/``embargo`` bundles."""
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

    n_assets = int(v2_q.shape[1])
    tickers: list[str] | None = None
    if test_bundle.get("tickers") is not None:
        tickers = _extract_ticker_sequence(test_bundle["tickers"], source_desc="test_bundle['tickers']")
    elif val2_bundle.get("tickers") is not None:
        tickers = _extract_ticker_sequence(val2_bundle["tickers"], source_desc="val2_bundle['tickers']")
    elif universe_json is not None:
        tickers = _load_tickers_from_universe_json(Path(universe_json))
    elif n_assets == 300 and _DEFAULT_300_UNIVERSE_PATH.is_file():
        tickers = _load_tickers_from_universe_json(_DEFAULT_300_UNIVERSE_PATH)
    if tickers is not None and len(tickers) != n_assets:
        tickers = None

    excl_syms, excl_idx = _resolve_ticker_exclusions(
        n_assets=n_assets,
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

    val1_path = _resolve_optional_bundle_path(fold_dir, ("val1_predictions.pt", "val_1_predictions.pt"))
    emb_path = _resolve_optional_bundle_path(fold_dir, ("embargo_predictions.pt", "embargo_23_predictions.pt"))
    val1_bundle_loaded = _load_optional_split_bundle(
        val1_path, quantiles=quantiles, cfg=cfg, n_assets=n_assets, excl_idx=excl_idx
    )
    emb_bundle_loaded = _load_optional_split_bundle(
        emb_path, quantiles=quantiles, cfg=cfg, n_assets=n_assets, excl_idx=excl_idx
    )

    v2_msg_count = _extract_bundle_msg_count(val2_bundle, (int(v2_q.shape[0]), n_assets))
    te_msg_count = _extract_bundle_msg_count(test_bundle, (int(te_q.shape[0]), n_assets))
    if v2_msg_count is None or te_msg_count is None:
        v2_msg_count = None
        te_msg_count = None

    te_target_vm = _extract_bundle_target_valid_mask(test_bundle, te_targets, te_vm)
    if te_target_vm is not None:
        te_tvm_1d = te_target_vm[:, :, 0] if te_target_vm.ndim == 3 else te_target_vm
        te_fin_1d = np.ascontiguousarray(te_tvm_1d & np.isfinite(te_targets[:, :, 0]), dtype=bool)
    else:
        te_fin_1d = np.ascontiguousarray(te_vm & np.isfinite(te_targets[:, :, 0]), dtype=bool)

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
        "test_target_valid_mask": te_target_vm,
        "te_fin_1d": te_fin_1d,
        "quantiles": quantiles,
        "val2_sigma_panel": v2_sig_panel,
        "test_sigma_panel": te_sig_panel,
        "val2_msg_vol": v2_msg,
        "test_msg_vol": te_msg,
        "val2_msg_count": v2_msg_count,
        "test_msg_count": te_msg_count,
        "val2_h_repr": v2_h_repr,
        "test_h_repr": te_h_repr,
        "val2_date_idx": _extract_bundle_date_idx(val2_bundle, int(v2_q.shape[0])),
        "test_date_idx": _extract_bundle_date_idx(test_bundle, int(te_q.shape[0])),
        "test_dates": _extract_bundle_dates(test_bundle, int(te_q.shape[0])),
        "val1": val1_bundle_loaded,
        "embargo": emb_bundle_loaded,
        "tickers": tickers,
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


def _select_nested_val2_config(
    fold_inputs: Mapping[str, Any],
    base_cfg: Stage2Config,
    *,
    val2_rf_daily: np.ndarray | None = None,
) -> tuple[Stage2Config, dict[str, Any]]:
    """Select ``(rebalance_every, scale_ewma_lambda, n_factors)`` strictly on an inner Val-2 split at 5 bps."""
    v2_out: Stage1Output = fold_inputs["val2_out"]
    v2_y: np.ndarray = fold_inputs["val2_targets"]
    t_v2 = int(v2_out.q_hat.shape[0])
    split = max(20, int(0.60 * t_v2))
    if t_v2 - split < 10:
        return base_cfg, {"selected": None, "reason": "val2_too_short", "grid": []}

    t_inner_ev = t_v2 - split
    inner_rf: np.ndarray | None = None
    if val2_rf_daily is not None:
        rf_arr = np.asarray(val2_rf_daily, dtype=np.float64)
        if rf_arr.ndim == 1 and rf_arr.size > split:
            rf_slice = rf_arr[split:]
            if rf_slice.size >= t_inner_ev:
                inner_rf = np.ascontiguousarray(rf_slice[:t_inner_ev], dtype=np.float64)
            else:
                pad = np.full(t_inner_ev - rf_slice.size, float(rf_slice[-1]), dtype=np.float64)
                inner_rf = np.ascontiguousarray(np.concatenate([rf_slice, pad], axis=0), dtype=np.float64)

    v2_vm = v2_out.valid_mask if v2_out.valid_mask is not None else torch.ones((t_v2, int(v2_out.q_hat.shape[1])), dtype=torch.bool)
    inner_tr = Stage1Output(q_hat=v2_out.q_hat[:split], sigma_h=v2_out.sigma_h[:split], valid_mask=v2_vm[:split])
    inner_ev = Stage1Output(q_hat=v2_out.q_hat[split:], sigma_h=v2_out.sigma_h[split:], valid_mask=v2_vm[split:])
    sp = fold_inputs.get("val2_sigma_panel")
    mv = fold_inputs.get("val2_msg_vol")

    target_cost_bps = 5.0
    best_sr = -float("inf")
    best_cfg = base_cfg
    best_tuple: dict[str, Any] | None = None
    grid_records: list[dict[str, Any]] = []
    for h_reb in (5, 10):
        for ewma_lam in (0.0, 0.90):
            for n_fac in (5, 10):
                cand_cfg = Stage2Config.from_mapping(
                    {
                        **base_cfg.to_dict(),
                        "rebalance_every": int(h_reb),
                        "scale_ewma_lambda": float(ewma_lam),
                        "n_factors": int(n_fac),
                        "bootstrap_reps": min(int(base_cfg.bootstrap_reps), 50),
                        "enable_port5_lora": False,
                        "enable_lora_all_cals": False,
                    }
                )
                sub_res = run_stage2_ablation_backtest(
                    inner_tr,
                    inner_ev,
                    val2_targets=v2_y[:split],
                    test_targets=v2_y[split:],
                    cfg=cand_cfg,
                    quantiles=fold_inputs["quantiles"],
                    val2_sigma_panel=sp[:split] if sp is not None else None,
                    test_sigma_panel=sp[split:] if sp is not None else None,
                    val2_msg_vol=mv[:split] if mv is not None else None,
                    test_msg_vol=mv[split:] if mv is not None else None,
                    rf_daily=inner_rf,
                    cal_levels=("Cal-4",),
                    port_levels=("Port-3",),
                    include_baselines=False,
                )
                p3 = next(
                    (
                        p
                        for p in sub_res["portfolios"]
                        if p["strategy_name"] == "Port-3"
                        and abs(float(p.get("cost_bps", -1.0)) - target_cost_bps) < 1e-6
                    ),
                    None,
                )
                sr_val = float(p3["net_sharpe"]) if p3 is not None else -float("inf")
                rec = {
                    "rebalance_every": h_reb,
                    "scale_ewma_lambda": ewma_lam,
                    "n_factors": n_fac,
                    "val2_port3_5bps_sharpe": sr_val,
                    "val2_port3_sharpe": sr_val,
                }
                grid_records.append(rec)
                if math.isfinite(sr_val) and sr_val > best_sr:
                    best_sr = sr_val
                    best_tuple = rec
                    best_cfg = Stage2Config.from_mapping(
                        {
                            **base_cfg.to_dict(),
                            "rebalance_every": int(h_reb),
                            "scale_ewma_lambda": float(ewma_lam),
                            "n_factors": int(n_fac),
                        }
                    )
    return best_cfg, {"selected": best_tuple, "grid": grid_records}


def _save_daily_returns_npz(
    run_dir: Path,
    ordered_results: Sequence[Mapping[str, Any]],
) -> Path | None:
    """Persist stitched per-strategy daily net return series into ``<run_dir>/daily_returns.npz``."""
    if not ordered_results or not all("daily_paths" in fr for fr in ordered_results):
        return None
    first_paths = ordered_results[0]["daily_paths"]
    arrays: dict[str, np.ndarray] = {}
    strat_keys: list[str] = []
    rf_parts: list[np.ndarray] = []
    first_key = next(iter(first_paths.keys()))
    for fr in ordered_results:
        rf_p = fr["daily_paths"][first_key].get("rf_daily")
        if rf_p is not None:
            rf_parts.append(np.asarray(rf_p, dtype=np.float64))
    for key in first_paths:
        strat_name, cost_bps = str(key[0]), float(key[1])
        npz_key = f"{strat_name}__{cost_bps:g}bps"
        concat_ret = np.ascontiguousarray(
            np.concatenate(
                [np.asarray(fr["daily_paths"][key]["net_returns"], dtype=np.float64) for fr in ordered_results],
                axis=0,
            ),
            dtype=np.float64,
        )
        arrays[npz_key] = concat_ret
        strat_keys.append(npz_key)
    n_days = int(next(iter(arrays.values())).size) if arrays else 0
    if rf_parts:
        arrays["rf_daily"] = np.ascontiguousarray(np.concatenate(rf_parts, axis=0), dtype=np.float64)
    arrays["strategy_keys"] = np.asarray(strat_keys, dtype=str)
    arrays["n_days"] = np.asarray(n_days, dtype=np.int64)
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "daily_returns.npz"
    np.savez_compressed(target, **arrays)  # type: ignore[arg-type]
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

        exit_taxonomy: dict[str, Any] | None = None
        delisting_haircut_map: dict[str, float] | None = None
        if getattr(args, "exit_taxonomy_json", None) is not None:
            tax_path = Path(args.exit_taxonomy_json)
            if not tax_path.is_file():
                raise FileNotFoundError(f"Exit taxonomy JSON not found: {tax_path}")
            loaded_tax = json.loads(tax_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_tax, Mapping):
                raise TypeError(f"Expected JSON object in {tax_path}, got {type(loaded_tax).__name__}")
            exit_taxonomy = dict(loaded_tax)
            delisting_haircut_map = resolve_delisting_haircut_map(
                exit_taxonomy, default_haircut=cfg.delisting_haircut
            )

        include_trailing = bool(getattr(args, "include_trailing_mtm", False))
        cal_gap_override = int(args.calendar_gap_bars) if getattr(args, "calendar_gap_bars", None) is not None else 0
        nested_select_flag = bool(getattr(args, "nested_val2_select", False))
        rf_csv_path = Path(args.rf_daily_csv) if getattr(args, "rf_daily_csv", None) is not None else None
        use_default_tbill = bool(getattr(args, "use_default_tbill_rf", False))

        fold_reports: dict[str, dict[str, Any]] = {}
        ordered_results: list[dict[str, Any]] = []
        nested_val2_selections: dict[str, Any] = {}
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
            rf_synth: np.ndarray | None = None
            t_te_s = int(synth_inputs["test_out"].q_hat.shape[0])
            n_mtm_s = t_te_s + (cfg.horizon - 1 if (include_trailing and cfg.horizon > 1) else 0)
            if rf_csv_path is not None:
                rf_synth = load_rf_daily_csv(rf_csv_path, n_days=n_mtm_s)
            elif use_default_tbill:
                rf_synth = get_default_tbill_rf_daily(n_mtm_s, start_year=2021)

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
                calendar_gap_bars=cal_gap_override,
                include_trailing_mtm=include_trailing,
                delisting_haircut_map=delisting_haircut_map,
                rf_daily=rf_synth,
                return_daily_paths=True,
            )
            fold_reports["synthetic_fold_1"] = {
                k: v for k, v in res.items() if k not in _INTERNAL_STITCH_KEYS
            }
            ordered_results.append(res)
        else:
            mode_label = "fold_dirs"
            carry_state: Mapping[str, Any] | None = None
            csv_day_offset = 0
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

                fold_cfg = cfg
                fold_key = f"fold_{idx}_{Path(fold_dir).name}"
                if nested_select_flag:
                    v2_out_f: Stage1Output = fold_inputs["val2_out"]
                    t_v2_f = int(v2_out_f.q_hat.shape[0])
                    v2_dates_f = fold_inputs.get("val2_dates")
                    val2_rf_fold: np.ndarray | None = None
                    if rf_csv_path is not None:
                        if v2_dates_f is not None:
                            val2_rf_fold = load_rf_daily_csv(
                                rf_csv_path,
                                dates=v2_dates_f,
                                n_days=t_v2_f,
                            )
                        else:
                            val2_rf_fold = load_rf_daily_csv(
                                rf_csv_path,
                                n_days=t_v2_f,
                                offset=max(0, csv_day_offset - t_v2_f),
                            )
                    elif use_default_tbill:
                        val2_rf_fold = get_default_tbill_rf_daily(
                            t_v2_f,
                            start_year=max(2018, min(2023, 2020 + idx - 1)),
                            dates=v2_dates_f,
                        )
                    fold_cfg, sel_info = _select_nested_val2_config(
                        fold_inputs,
                        cfg,
                        val2_rf_daily=val2_rf_fold,
                    )
                    nested_val2_selections[fold_key] = sel_info

                t_te_f = int(fold_inputs["test_out"].q_hat.shape[0])
                h_f = int(fold_inputs["test_out"].q_hat.shape[2])
                n_mtm_f = t_te_f + (h_f - 1 if (include_trailing and h_f > 1) else 0)
                test_dates_f = fold_inputs.get("test_dates")
                rf_fold: np.ndarray | None = None
                if rf_csv_path is not None:
                    rf_fold = load_rf_daily_csv(
                        rf_csv_path,
                        dates=test_dates_f,
                        n_days=(t_te_f if test_dates_f is not None else n_mtm_f),
                        offset=csv_day_offset,
                    )
                elif use_default_tbill:
                    rf_fold = get_default_tbill_rf_daily(
                        t_te_f if test_dates_f is not None else n_mtm_f,
                        start_year=min(2023, 2020 + idx),
                        dates=test_dates_f,
                    )
                csv_day_offset += n_mtm_f

                v1_b = fold_inputs.get("val1")
                em_b = fold_inputs.get("embargo")
                res = run_stage2_ablation_backtest(
                    fold_inputs["val2_out"],
                    fold_inputs["test_out"],
                    val2_targets=fold_inputs["val2_targets"],
                    test_targets=fold_inputs["test_targets"],
                    cfg=fold_cfg,
                    quantiles=fold_inputs["quantiles"],
                    val2_sigma_panel=fold_inputs["val2_sigma_panel"],
                    test_sigma_panel=fold_inputs["test_sigma_panel"],
                    val2_msg_vol=fold_inputs["val2_msg_vol"],
                    test_msg_vol=fold_inputs["test_msg_vol"],
                    val2_msg_count=fold_inputs.get("val2_msg_count"),
                    test_msg_count=fold_inputs.get("test_msg_count"),
                    test_target_valid_mask=fold_inputs.get("test_target_valid_mask"),
                    val2_h_repr=fold_inputs["val2_h_repr"],
                    test_h_repr=fold_inputs["test_h_repr"],
                    val1_out=v1_b["out"] if v1_b is not None else None,
                    val1_targets=v1_b["targets"] if v1_b is not None else None,
                    val1_valid_mask=v1_b["valid_mask"] if v1_b is not None else None,
                    val1_sigma_panel=v1_b["sigma_panel"] if v1_b is not None else None,
                    val1_msg_vol=v1_b["msg_vol"] if v1_b is not None else None,
                    val1_msg_count=v1_b["msg_count"] if v1_b is not None else None,
                    val1_h_repr=v1_b["h_repr"] if v1_b is not None else None,
                    val1_date_idx=v1_b["date_idx"] if v1_b is not None else None,
                    embargo_out=em_b["out"] if em_b is not None else None,
                    embargo_targets=em_b["targets"] if em_b is not None else None,
                    embargo_valid_mask=em_b["valid_mask"] if em_b is not None else None,
                    embargo_sigma_panel=em_b["sigma_panel"] if em_b is not None else None,
                    embargo_msg_vol=em_b["msg_vol"] if em_b is not None else None,
                    embargo_msg_count=em_b["msg_count"] if em_b is not None else None,
                    embargo_h_repr=em_b["h_repr"] if em_b is not None else None,
                    embargo_date_idx=em_b["date_idx"] if em_b is not None else None,
                    val2_date_idx=fold_inputs.get("val2_date_idx"),
                    test_date_idx=fold_inputs.get("test_date_idx"),
                    calendar_gap_bars=cal_gap_override,
                    include_trailing_mtm=include_trailing,
                    tickers=fold_inputs.get("tickers"),
                    delisting_haircut_map=delisting_haircut_map,
                    rf_daily=rf_fold,
                    initial_state=carry_state,
                    return_daily_paths=True,
                )
                carry_state = res["terminal_state"]
                fold_reports[fold_key] = {
                    k: v for k, v in res.items() if k not in _INTERNAL_STITCH_KEYS
                }
                ordered_results.append(res)

        agg_cal, agg_ports, agg_lora = stitch_multifold_backtest_summaries(ordered_results, cfg=cfg)
        run_dir = runs_dir / run_id
        npz_path = _save_daily_returns_npz(run_dir, ordered_results)

        report_payload: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode_label,
            "n_folds": len(ordered_results),
            "config": cfg.to_dict(),
            "excluded_tickers": resolved_excluded_tickers,
            "excluded_ticker_indices": resolved_excluded_indices,
            "include_trailing_mtm": include_trailing,
            "use_default_tbill_rf": use_default_tbill,
            "rf_daily_csv": str(rf_csv_path) if rf_csv_path is not None else None,
            "exit_taxonomy_json": str(args.exit_taxonomy_json) if getattr(args, "exit_taxonomy_json", None) is not None else None,
            "daily_returns_npz": str(npz_path) if npz_path is not None else None,
            "calibration_ladder": agg_cal,
            "portfolios": agg_ports,
            "lora_summary": agg_lora,
            "folds": fold_reports,
        }
        if nested_val2_selections:
            report_payload["nested_val2_selections"] = nested_val2_selections
        if isinstance(agg_lora, Mapping) and "single_horizon_lora_summary" in agg_lora:
            report_payload["single_horizon_lora_summary"] = agg_lora["single_horizon_lora_summary"]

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
