"""Stage 2 walk-forward daily MTM backtest simulator, classical baselines, and ablation ladders.

Grounded in:
- Ledoit & Wolf (2008), *Robust performance hypothesis testing with the Sharpe ratio*
  (circular block bootstrap two-sided Sharpe difference p-values).
- Chen et al. (2025), *Adaptive Alpha Weighting with PPO*
  [models/algo_traiding/Chen_2025_Adaptive_Alpha_PPO.pdf | p. 13 | Sec. 3.4.4]
  (daily mark-to-market drifted weights, proportional transaction costs, and downside tail metrics).
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6-7, 19, 25]
  (selection-bias-invariant ellipsoidal SOCP vs. marginal box optimization and detached-radius LoRA).

Sign convention for tail risk metrics:
- ``var_5pct`` and ``cvar_5pct`` report realized daily 95% VaR and CVaR on the loss scale
  ``loss_d = -r_{p,net,d}`` (positive values denote daily portfolio losses, with ``cvar_5pct >= var_5pct``).
"""

from __future__ import annotations

import csv
import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
import torch
from scipy import special, stats  # type: ignore[import-untyped]
from sklearn.covariance import LedoitWolf  # type: ignore[import-untyped]

from src.stage1.contracts import Stage1Output
from src.stage2.conformal_set import (
    ConformalSetStep,
    conformal_superquantile,
    evaluate_calibration_step_coverage,
    finite_sample_conformal_quantile,
    run_causal_calibration_ladder,
)
from src.stage2.contracts import (
    CALIBRATION_LEVELS,
    CLASSICAL_BASELINES,
    PORTFOLIO_LEVELS,
    STAGE2_DEFAULT_QUANTILES,
    CalibrationLevel,
    ClassicalBaselineName,
    PortfolioLevel,
    PortfolioStepOutput,
    Stage2BacktestSummary,
    Stage2Config,
)
from src.stage2.covariance import (
    WoodburyFactorCovariance,
    aggregate_targets_funnel,
    causal_calibration_indices,
    compute_trajectory_funnel_weights,
    extract_stage1_funnel_inputs,
    split_val2_lora_and_warmup,
)
from src.stage2.lora_adapter import fit_val2_detached_lora
from src.stage2.socp_solver import (
    SOCPMode,
    SOCPSolveResult,
    SolverBackend,
    compute_leverage_dial,
    project_simplex,
    solve_historical_min_cvar_simplex,
    solve_min_variance_simplex,
    solve_risk_parity_simplex,
    solve_smooth_socp,
)

_TRADING_DAYS_PER_YEAR: float = 252.0
_SQRT_252: float = math.sqrt(_TRADING_DAYS_PER_YEAR)
_EULER_GAMMA: float = 0.5772156649015329

# Approximate FRED DGS3MO monthly average annualized yields (in decimal, e.g. 0.045 = 4.5%) for 2021-2023.
_DEFAULT_TBILL_MONTHLY_ANNUAL_2021_2023: dict[tuple[int, int], float] = {
    (2021, 1): 0.0008, (2021, 2): 0.0004, (2021, 3): 0.0003, (2021, 4): 0.0002,
    (2021, 5): 0.0002, (2021, 6): 0.0004, (2021, 7): 0.0005, (2021, 8): 0.0005,
    (2021, 9): 0.0004, (2021, 10): 0.0005, (2021, 11): 0.0005, (2021, 12): 0.0006,
    (2022, 1): 0.0015, (2022, 2): 0.0033, (2022, 3): 0.0045, (2022, 4): 0.0076,
    (2022, 5): 0.0099, (2022, 6): 0.0154, (2022, 7): 0.0230, (2022, 8): 0.0272,
    (2022, 9): 0.0322, (2022, 10): 0.0387, (2022, 11): 0.0432, (2022, 12): 0.0436,
    (2023, 1): 0.0469, (2023, 2): 0.0479, (2023, 3): 0.0486, (2023, 4): 0.0507,
    (2023, 5): 0.0531, (2023, 6): 0.0542, (2023, 7): 0.0549, (2023, 8): 0.0556,
    (2023, 9): 0.0556, (2023, 10): 0.0560, (2023, 11): 0.0552, (2023, 12): 0.0544,
}


def get_default_tbill_rf_daily(
    n_days: int,
    *,
    start_year: int = 2021,
    dates: Sequence[str] | None = None,
) -> np.ndarray:
    """Return approximate historical 2021-2023 US 3M T-bill daily simple risk-free rate vector ``[n_days]``."""
    n_int = int(n_days)
    if n_int < 0:
        raise ValueError(f"n_days must be >= 0, got {n_days}")
    if n_int == 0:
        return np.empty(0, dtype=np.float64)

    ordered_keys = sorted(_DEFAULT_TBILL_MONTHLY_ANNUAL_2021_2023.keys())
    if dates is not None:
        if len(dates) != n_int:
            raise ValueError(f"len(dates)={len(dates)} does not match n_days={n_int}")
        ann = np.empty(n_int, dtype=np.float64)
        for i, d_str in enumerate(dates):
            parts = str(d_str).strip()[:10].split("-")
            ym = (int(parts[0]), int(parts[1])) if len(parts) >= 2 else (start_year, 1)
            if ym < ordered_keys[0]:
                ym = ordered_keys[0]
            elif ym > ordered_keys[-1]:
                ym = ordered_keys[-1]
            ann[i] = _DEFAULT_TBILL_MONTHLY_ANNUAL_2021_2023[ym]
    else:
        start_ym = (int(start_year), 1)
        sub_keys = [k for k in ordered_keys if k >= start_ym] or ordered_keys
        n_months = len(sub_keys)
        month_idx = np.minimum((np.arange(n_int, dtype=np.int64) * 12) // int(_TRADING_DAYS_PER_YEAR), n_months - 1)
        ann = np.array([_DEFAULT_TBILL_MONTHLY_ANNUAL_2021_2023[sub_keys[int(m)]] for m in month_idx], dtype=np.float64)

    daily = np.power(1.0 + ann, 1.0 / _TRADING_DAYS_PER_YEAR) - 1.0
    return np.ascontiguousarray(daily, dtype=np.float64)


def load_rf_daily_csv(
    csv_path: str | Path,
    *,
    dates: Sequence[str] | None = None,
    n_days: int | None = None,
    offset: int = 0,
) -> np.ndarray:
    """Load daily simple risk-free rate vector from a CSV file (accepting ``rf_daily``, ``rf``, or FRED ``DGS3MO``)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Risk-free rate CSV not found: {path}")

    date_to_rate: dict[str, float] = {}
    ordered_rates: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Risk-free rate CSV {path} has no header row")
        fields_lower = {f.strip().lower(): f for f in reader.fieldnames}
        date_col = fields_lower.get("date") or fields_lower.get("observation_date")
        rate_col: str | None = None
        is_annual_pct = False
        for cand, is_pct in (
            ("rf_daily", False),
            ("rf", False),
            ("rate_daily", False),
            ("dgs3mo", True),
            ("tbill_3m", True),
            ("yield_pct", True),
            ("rate", False),
            ("yield", True),
        ):
            if cand in fields_lower:
                rate_col = fields_lower[cand]
                is_annual_pct = is_pct
                break
        if rate_col is None:
            raise ValueError(f"Could not find rate column in {path}; header={reader.fieldnames}")

        raw_vals: list[float] = []
        raw_dates: list[str] = []
        for row in reader:
            raw_v = row.get(rate_col)
            if raw_v is None:
                continue
            s = str(raw_v).strip()
            if not s or s == ".":
                continue
            val = float(s)
            if not math.isfinite(val):
                continue
            raw_vals.append(val)
            raw_dates.append(str(row[date_col]).strip()[:10] if date_col is not None else "")

    if not raw_vals:
        raise ValueError(f"No valid numeric risk-free rate rows found in {path}")

    vals_arr = np.asarray(raw_vals, dtype=np.float64)
    if is_annual_pct or float(np.median(np.abs(vals_arr))) > 0.05:
        # Annualized percentage (e.g., FRED DGS3MO = 4.50 for 4.50%).
        daily_arr = np.power(np.maximum(1.0 + vals_arr / 100.0, 1e-8), 1.0 / _TRADING_DAYS_PER_YEAR) - 1.0
    else:
        daily_arr = vals_arr

    for d_str, r_val in zip(raw_dates, daily_arr.tolist(), strict=True):
        if d_str:
            date_to_rate[d_str] = float(r_val)
        ordered_rates.append(float(r_val))

    if dates is not None:
        out = np.empty(len(dates), dtype=np.float64)
        last_val = ordered_rates[0]
        for i, d_str in enumerate(dates):
            key = str(d_str).strip()[:10]
            if key in date_to_rate:
                last_val = date_to_rate[key]
            out[i] = last_val
        return np.ascontiguousarray(out, dtype=np.float64)

    arr_out = np.asarray(ordered_rates, dtype=np.float64)
    if n_days is not None:
        n_int = int(n_days)
        off_int = max(0, int(offset))
        if off_int >= arr_out.size:
            return np.full(n_int, float(arr_out[-1]), dtype=np.float64)
        sliced = arr_out[off_int:]
        if sliced.size == n_int:
            return np.ascontiguousarray(sliced, dtype=np.float64)
        if sliced.size > n_int:
            return np.ascontiguousarray(sliced[:n_int], dtype=np.float64)
        pad = np.full(n_int - sliced.size, float(sliced[-1]), dtype=np.float64)
        return np.ascontiguousarray(np.concatenate([sliced, pad], axis=0), dtype=np.float64)
    return np.ascontiguousarray(arr_out, dtype=np.float64)


def _resolve_rf_daily_vec(
    t_len: int,
    risk_free_annual: float,
    rf_daily: np.ndarray | None,
) -> np.ndarray:
    if rf_daily is None:
        scalar = float((1.0 + float(risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
        return np.full(t_len, scalar, dtype=np.float64)
    arr = np.asarray(rf_daily, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"rf_daily must be a finite 1D array, got shape {arr.shape}")
    if arr.size == t_len:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"rf_daily length {arr.size} does not match return horizon {t_len}")


def resolve_delisting_haircut_map(
    exit_taxonomy: Mapping[str, Any] | None,
    *,
    default_haircut: float = 0.0,
) -> dict[str, float]:
    """Convert a per-ticker exit taxonomy mapping into ``{TICKER: terminal_return_haircut}`` in ``[-1, 0]``.

    Follows Shumway (1997, *J. Finance*): confirmed ``distress_bankruptcy`` exits apply
    ``-0.55`` for NASDAQ-listed tickers and ``-0.30`` for NYSE/default tickers, while
    ``ma_buyout``, ``ticker_rename``, and ``fnspid_csv_gap`` apply ``0.0``.
    """
    if exit_taxonomy is None:
        return {}
    out: dict[str, float] = {}
    for raw_sym, raw_entry in exit_taxonomy.items():
        sym = str(raw_sym).strip().upper()
        if not sym:
            continue
        if isinstance(raw_entry, (int, float)) and not isinstance(raw_entry, bool):
            hc = float(raw_entry)
        elif isinstance(raw_entry, Mapping):
            if "haircut" in raw_entry and raw_entry["haircut"] is not None:
                hc = float(raw_entry["haircut"])
            else:
                cause = str(raw_entry.get("cause", raw_entry.get("exit_cause", ""))).strip().lower()
                exch = str(raw_entry.get("exchange", "NYSE")).strip().upper()
                if cause in ("distress_bankruptcy", "bankruptcy", "ch11", "distress", "performance_delist"):
                    hc = -0.55 if "NAS" in exch else -0.30
                elif cause in ("ma_buyout", "merger", "buyout", "ticker_rename", "rename", "fnspid_csv_gap", "csv_gap"):
                    hc = 0.0
                else:
                    hc = float(default_haircut)
        else:
            cause_s = str(raw_entry).strip().lower()
            if cause_s in ("distress_bankruptcy", "bankruptcy", "ch11", "distress", "performance_delist"):
                hc = -0.30
            elif cause_s in ("ma_buyout", "merger", "buyout", "ticker_rename", "rename", "fnspid_csv_gap", "csv_gap"):
                hc = 0.0
            else:
                hc = float(default_haircut)
        if not math.isfinite(hc) or not (-1.0 <= hc <= 0.0):
            raise ValueError(f"Invalid delisting haircut {hc!r} for ticker {sym!r}; expected [-1, 0]")
        out[sym] = hc
    return out


def apply_terminal_delisting_haircuts(
    daily_ret: np.ndarray,
    valid_mask: np.ndarray,
    *,
    default_haircut: float = 0.0,
    tickers: Sequence[str] | None = None,
    delisting_haircut_map: Mapping[str, float] | None = None,
    targets_1d_finite: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Apply terminal exit haircuts on permanently untradable transitions without altering tradable bars.

    An asset ``k`` permanently exits at bar ``d >= 1`` iff ``valid_mask[d - 1, k]`` is ``True``
    and ``valid_mask[d:, k]`` is entirely ``False``. When ``targets_1d_finite`` marks ``last_valid``
    as non-finite (e.g. causal ``is_tradable`` with ``NaN`` terminal return), the haircut is applied
    directly at ``last_valid``; otherwise it is placed on ``exit_bar`` (and also settled on
    rebalance liquidation inside ``_simulate_daily_mtm_with_terminal`` if ``exit_bar`` lands on a
    rebalance bar under ``execution_lag_bars == 0``).
    """
    ret_out = np.ascontiguousarray(daily_ret, dtype=np.float64).copy()
    vm = np.asarray(valid_mask, dtype=bool)
    if ret_out.ndim != 2 or vm.shape != ret_out.shape:
        raise ValueError(f"Shape mismatch: daily_ret={ret_out.shape} vs valid_mask={vm.shape}")
    t_len, n_assets = ret_out.shape
    fin_mask: np.ndarray | None = None
    if targets_1d_finite is not None:
        fin_mask = np.asarray(targets_1d_finite, dtype=bool)
        if fin_mask.shape != (t_len, n_assets):
            raise ValueError(f"targets_1d_finite shape {fin_mask.shape} != {(t_len, n_assets)}")
    events: list[dict[str, Any]] = []
    if t_len < 2 or n_assets == 0:
        return ret_out, events

    hc_map_upper: dict[str, float] = (
        {str(k).strip().upper(): float(v) for k, v in delisting_haircut_map.items()}
        if delisting_haircut_map is not None
        else {}
    )
    if tickers is not None and len(tickers) != n_assets:
        raise ValueError(f"len(tickers)={len(tickers)} does not match n_assets={n_assets}")

    for k in range(n_assets):
        col = vm[:, k]
        if not np.any(col) or bool(col[-1]):
            continue
        last_valid = int(np.flatnonzero(col)[-1])
        exit_bar = last_valid + 1
        if exit_bar >= t_len:
            continue
        sym = str(tickers[k]).strip().upper() if tickers is not None else f"ASSET_{k}"
        if tickers is not None and sym in hc_map_upper:
            hc = float(hc_map_upper[sym])
        else:
            hc = float(default_haircut)
        if not math.isfinite(hc) or not (-1.0 <= hc <= 0.0):
            raise ValueError(f"Invalid delisting haircut {hc!r} for {sym!r}; expected [-1, 0]")
        applied_bar = last_valid if (fin_mask is not None and not bool(fin_mask[last_valid, k])) else exit_bar
        if hc != 0.0:
            ret_out[applied_bar, k] = hc
        events.append(
            {
                "asset_idx": int(k),
                "ticker": sym,
                "exit_bar": int(exit_bar),
                "applied_bar": int(applied_bar),
                "haircut": float(hc),
            }
        )
    return ret_out, events


def extract_trailing_daily_simple_returns(
    test_targets: np.ndarray | torch.Tensor,
    valid_mask_last: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Extract the ``H - 1`` trailing daily simple returns from ``test_targets[-1, :, 1..H-1] - test_targets[-1, :, 0..H-2]``."""
    arr = _as_float64(test_targets)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[2] < 1:
        raise ValueError(f"Expected 3D test_targets [T>=1, N, H>=1], got shape {arr.shape}")
    _, n_assets, h_len = arr.shape
    if h_len <= 1:
        return np.empty((0, n_assets), dtype=np.float64)

    last_row = arr[-1]  # [N, H]
    diffs_log = last_row[:, 1:] - last_row[:, :-1]  # [N, H - 1]
    diffs_log_tn = diffs_log.T  # [H - 1, N]
    finite = np.isfinite(last_row[:, 1:].T) & np.isfinite(last_row[:, :-1].T)
    if valid_mask_last is not None:
        vm_last = (
            valid_mask_last.detach().cpu().numpy()
            if isinstance(valid_mask_last, torch.Tensor)
            else np.asarray(valid_mask_last)
        )
        vm_arr = np.asarray(vm_last, dtype=bool)
        if vm_arr.shape != (n_assets,):
            raise ValueError(f"Expected valid_mask_last shape ({n_assets},), got {vm_arr.shape}")
        tradable = finite & vm_arr[None, :]
    else:
        tradable = finite
    clipped = np.clip(np.where(tradable, diffs_log_tn, 0.0), -5.0, 5.0)
    out = np.where(tradable, np.expm1(clipped), 0.0)
    assert out.shape == (h_len - 1, n_assets)
    return np.ascontiguousarray(out, dtype=np.float64)


DEFAULT_DSR_N_TRIALS_REF: int = 14
_LEGG_NODES_256, _LEGG_WEIGHTS_256 = np.polynomial.legendre.leggauss(256)
_LOG_SQRT_2PI: float = 0.5 * math.log(2.0 * math.pi)
_STD_NORMAL_Z_GRID: np.ndarray = 12.0 * _LEGG_NODES_256
_STD_NORMAL_W_GRID: np.ndarray = 12.0 * _LEGG_WEIGHTS_256
_STD_NORMAL_LOG_PHI: np.ndarray = -_LOG_SQRT_2PI - 0.5 * (_STD_NORMAL_Z_GRID * _STD_NORMAL_Z_GRID)
_STD_NORMAL_LOG_CDF: np.ndarray = np.asarray(special.log_ndtr(_STD_NORMAL_Z_GRID), dtype=np.float64)


def _exact_iid_normal_max_int(m: int) -> float:
    """Exact ``E[max_{1<=i<=m} Z_i]`` for i.i.d. ``Z_i ~ N(0, 1)`` via 256-pt Gauss-Legendre quadrature."""
    if m <= 1:
        return 0.0
    if m <= 500:
        z_grid = _STD_NORMAL_Z_GRID
        w_grid = _STD_NORMAL_W_GRID
        log_phi = _STD_NORMAL_LOG_PHI
        log_cdf = _STD_NORMAL_LOG_CDF
    else:
        z_mode = float(stats.norm.ppf(1.0 - 1.0 / float(m)))
        lo = max(-12.0, z_mode - 8.0)
        hi = z_mode + 8.0
        half_span = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        z_grid = mid + half_span * _LEGG_NODES_256
        w_grid = half_span * _LEGG_WEIGHTS_256
        log_phi = -_LOG_SQRT_2PI - 0.5 * (z_grid * z_grid)
        log_cdf = np.asarray(special.log_ndtr(z_grid), dtype=np.float64)
    log_density = math.log(float(m)) + log_phi + float(m - 1) * log_cdf
    val = float(np.sum(w_grid * z_grid * np.exp(np.clip(log_density, -745.0, 700.0))))
    return max(0.0, val) if math.isfinite(val) else 0.0


def exact_iid_normal_max(m_trials: float) -> float:
    """Exact expected maximum of ``m_trials`` i.i.d. standard normals (continuous for ``m_trials >= 1``).

    Computes ``E[max_{1<=i<=m} Z_i] = m * int z * phi(z) * Phi(z)^{m-1} dz`` via 256-point
    Gauss-Legendre quadrature in log-CDF space for integers ``m >= 2``, with linear interpolation
    between ``floor(m_trials)`` and ``ceil(m_trials)`` for non-integer effective trial counts.
    Strictly positive and strictly increasing for all ``m_trials > 1.0`` (``0.0`` at ``m_trials <= 1.0``).
    """
    m_f = float(m_trials)
    if not math.isfinite(m_f) or m_f <= 1.0:
        return 0.0
    m_lo = math.floor(m_f)
    frac = m_f - float(m_lo)
    if frac <= 1e-12:
        return _exact_iid_normal_max_int(m_lo)
    v_lo = _exact_iid_normal_max_int(m_lo)
    v_hi = _exact_iid_normal_max_int(m_lo + 1)
    return float(v_lo + frac * (v_hi - v_lo))


def exact_corr_normal_max(
    corr: np.ndarray,
    *,
    n_mc: int = 100_000,
    seed: int = 42,
) -> float:
    """Antithetic Monte Carlo expectation ``E[max_{1<=i<=M} G_i]`` for ``G ~ N(0, corr)``."""
    c_raw = np.asarray(corr, dtype=np.float64)
    if c_raw.ndim != 2 or c_raw.shape[0] != c_raw.shape[1]:
        raise ValueError(f"corr must be a square 2D matrix, got shape {c_raw.shape}")
    m_dim = int(c_raw.shape[0])
    if m_dim <= 1:
        return 0.0
    if not np.all(np.isfinite(c_raw)):
        raise ValueError("corr matrix must contain only finite entries")
    c_sym = 0.5 * (c_raw + c_raw.T)
    np.fill_diagonal(c_sym, 1.0)
    vals, vecs = np.linalg.eigh(c_sym)
    vals = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
    chol_like = vecs * np.sqrt(vals)[None, :]

    half = max(1, int(n_mc) // 2)
    rng = np.random.default_rng(int(seed))
    if half * m_dim <= 2_000_000:
        z = rng.standard_normal((half, m_dim))
        g_pos = z @ chol_like.T
        g_neg = -g_pos
        est = 0.5 * (float(g_pos.max(axis=1).mean()) + float(g_neg.max(axis=1).mean()))
        return float(max(0.0, est))

    chunk = max(1, 500_000 // m_dim)
    total = 0.0
    done = 0
    while done < half:
        cur = min(chunk, half - done)
        z = rng.standard_normal((cur, m_dim))
        g_pos = z @ chol_like.T
        total += float(g_pos.max(axis=1).sum() + (-g_pos).max(axis=1).sum())
        done += cur
    return float(max(0.0, total / (2.0 * float(half))))


def compute_correlated_null_dsr(
    sharpe_daily: float,
    *,
    n_obs: int,
    skew: float,
    kurt_pearson: float,
    corr_matrix: np.ndarray,
    n_mc: int = 100_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute DSR under the exact correlated-Gaussian null ``SR_hat ~ N(0, C / (T - 1))``.

    Returns ``(dsr_corr, sr_star_daily)`` using ``sr_star_daily = E[max_i G_i] / sqrt(T - 1)``
    with the Lo (2002) / Bailey & Lopez de Prado (2014) non-normal PSR variance scaling.
    """
    t_eff = max(int(n_obs) - 1, 1)
    sqrt_tm1 = math.sqrt(float(t_eff))
    e_max = exact_corr_normal_max(corr_matrix, n_mc=n_mc, seed=seed)
    sr_star_daily = e_max / sqrt_tm1
    sr_hat = float(sharpe_daily)
    if not math.isfinite(sr_hat) or int(n_obs) < 2:
        return 0.5, float(sr_star_daily)
    skew_v = float(skew) if math.isfinite(float(skew)) else 0.0
    kurt_v = float(kurt_pearson) if (math.isfinite(float(kurt_pearson)) and float(kurt_pearson) >= 1.0) else 3.0
    var_factor = max(1.0 - skew_v * sr_hat + 0.25 * (kurt_v - 1.0) * (sr_hat * sr_hat), 1e-8)
    z_dsr = (sr_hat - sr_star_daily) * sqrt_tm1 / math.sqrt(var_factor)
    dsr_corr = float(stats.norm.cdf(z_dsr))
    return (dsr_corr if math.isfinite(dsr_corr) else 0.5), float(sr_star_daily)


def _compute_trial_correlation_matrix(
    return_series: Sequence[np.ndarray] | Mapping[Any, np.ndarray],
) -> np.ndarray | None:
    """Return the cleaned, symmetrized, unit-diagonal sample correlation matrix for valid trial series."""
    raw_list = list(return_series.values()) if isinstance(return_series, Mapping) else list(return_series)
    valid_vecs: list[np.ndarray] = []
    for arr in raw_list:
        v = np.asarray(arr, dtype=np.float64)
        if v.ndim != 1 or v.size < 4:
            continue
        fin = np.isfinite(v)
        if int(np.sum(fin)) < 4:
            continue
        sd = float(np.std(v[fin], ddof=1))
        if not math.isfinite(sd) or sd <= 1e-12:
            continue
        valid_vecs.append(v)

    if len(valid_vecs) <= 1:
        return None

    min_len = min(int(v.size) for v in valid_vecs)
    if min_len < 4:
        return None
    mat = np.column_stack([v[-min_len:] for v in valid_vecs])
    row_mask = np.all(np.isfinite(mat), axis=1)
    if int(np.sum(row_mask)) < 4:
        return None
    mat = mat[row_mask]

    stds = np.std(mat, axis=0, ddof=1)
    keep = np.isfinite(stds) & (stds > 1e-12)
    mat = mat[:, keep]
    n_kept = int(mat.shape[1])
    if n_kept <= 1:
        return None

    corr = np.asarray(np.corrcoef(mat, rowvar=False), dtype=np.float64)
    if corr.shape != (n_kept, n_kept) or not np.all(np.isfinite(corr)):
        return None
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def compute_effective_n_trials(
    return_series: Sequence[np.ndarray] | Mapping[Any, np.ndarray],
) -> float:
    """Compute correlation-adjusted effective number of independent trials ``N_eff`` (spectral participation ratio; Meucci 2009 / Random Matrix Theory, not Bailey & Lopez de Prado 2014 Appendix A.3).

    Uses the participation ratio of the candidate excess-return correlation matrix ``C``:
        ``N_eff = tr(C)^2 / tr(C^2) = (sum_i lambda_i)^2 / sum_i lambda_i^2``
    with non-negative clipped eigenvalues ``lambda_i >= 0``, clamped to ``[1.0, N_valid]``.
    Returns ``1.0`` for degenerate, single-strategy, or constant-return inputs.
    """
    corr = _compute_trial_correlation_matrix(return_series)
    if corr is None:
        return 1.0
    n_kept = int(corr.shape[0])

    eigvals = np.maximum(np.asarray(np.linalg.eigvalsh(corr), dtype=np.float64), 0.0)
    tr_c = float(np.sum(eigvals))
    tr_c2 = float(np.sum(eigvals * eigvals))
    if not (math.isfinite(tr_c) and math.isfinite(tr_c2)) or tr_c2 <= 1e-15:
        return 1.0

    n_eff = (tr_c * tr_c) / tr_c2
    if not math.isfinite(n_eff):
        return 1.0
    return float(min(max(n_eff, 1.0), float(n_kept)))


def compute_dsr_and_mintrl(
    returns: np.ndarray,
    *,
    sr_benchmark_daily: float = 0.0,
    n_trials: float = 1,
    sr_trials_std_daily: float | None = None,
    rf_daily: np.ndarray | float = 0.0,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) and MinTRL (in trading days).

    Returns ``(dsr, mintrl)`` where ``mintrl`` is ``None`` when observed Sharpe does not exceed the benchmark.
    """
    r_raw = np.asarray(returns, dtype=np.float64)
    if r_raw.ndim != 1:
        raise ValueError(f"Expected 1D returns, got shape {r_raw.shape}")
    if isinstance(rf_daily, np.ndarray):
        rf_vec = np.asarray(rf_daily, dtype=np.float64)
        if rf_vec.shape != r_raw.shape:
            raise ValueError(f"rf_daily shape {rf_vec.shape} != returns shape {r_raw.shape}")
        excess = r_raw - rf_vec
    else:
        excess = r_raw - float(rf_daily)
    excess = excess[np.isfinite(excess)]
    t_len = int(excess.size)
    if t_len < 4:
        return None, None
    sd = float(np.std(excess, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return None, None
    sr_hat = float(np.mean(excess)) / sd

    skew_val = float(stats.skew(excess, bias=False))
    kurt_val = float(stats.kurtosis(excess, fisher=False, bias=False))
    if not math.isfinite(skew_val):
        skew_val = 0.0
    if not math.isfinite(kurt_val):
        kurt_val = 3.0

    # Sharpe estimation variance scaling factor (Lo 2002 / Bailey & Lopez de Prado 2014 Eq. 8).
    var_factor = max(1.0 - skew_val * sr_hat + 0.25 * (kurt_val - 1.0) * (sr_hat * sr_hat), 1e-8)

    m_raw = float(n_trials)
    m_trials = max(1.0, m_raw) if math.isfinite(m_raw) else 1.0
    if m_trials > 1.0 and sr_trials_std_daily is not None and sr_trials_std_daily > 0.0 and math.isfinite(sr_trials_std_daily):
        ev_mult = exact_iid_normal_max(m_trials)
        sr_star = float(sr_trials_std_daily) * ev_mult
    else:
        sr_star = float(sr_benchmark_daily)

    z_dsr = (sr_hat - sr_star) * math.sqrt(float(t_len - 1)) / math.sqrt(var_factor)
    dsr = float(stats.norm.cdf(z_dsr))
    if not math.isfinite(dsr):
        return None, None

    if sr_hat > sr_star + 1e-12:
        z_conf = float(stats.norm.ppf(float(confidence)))
        mintrl = 1.0 + var_factor * ((z_conf / (sr_hat - sr_star)) ** 2)
        mintrl_out: float | None = float(mintrl) if math.isfinite(mintrl) else None
    else:
        mintrl_out = None
    return dsr, mintrl_out


def _is_candidate_strategy(name: str) -> bool:
    """Return True for Stage 2 ``Port-*`` candidate strategies (excluding classical baselines/strawmen)."""
    return str(name).startswith("Port-")


def romano_wolf_stepdown_pvalues(
    cand_returns: Mapping[str, np.ndarray],
    ref_returns: np.ndarray,
    *,
    block_len: int = 10,
    n_boot: int = 5000,
    seed: int = 42,
    alternative: Literal["two-sided", "greater"] = "two-sided",
) -> dict[str, float]:
    """Romano & Wolf (2005, 2016) studentized circular block-bootstrap stepdown FWER p-values.

    Supports ``alternative="two-sided"`` (|SR_a - SR_b|) and ``alternative="greater"``
    (one-sided upper-tail SR_a > SR_b).
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', got {alternative!r}")
    if not cand_returns:
        return {}
    ref_raw = np.asarray(ref_returns, dtype=np.float64)
    if ref_raw.ndim != 1:
        raise ValueError(f"ref_returns must be 1D, got shape {ref_raw.shape}")
    names = list(cand_returns.keys())
    s_cnt = len(names)
    t_len = int(ref_raw.size)
    if t_len < 4 or int(n_boot) < 1:
        return {name: 1.0 for name in names}
    one_sided = alternative == "greater"

    finite = np.isfinite(ref_raw)
    cand_arrays: list[np.ndarray] = []
    for name in names:
        arr = np.asarray(cand_returns[name], dtype=np.float64)
        if arr.shape != (t_len,):
            raise ValueError(f"Candidate {name!r} shape {arr.shape} != ref shape {(t_len,)}")
        cand_arrays.append(arr)
        finite = finite & np.isfinite(arr)

    b_vec = np.ascontiguousarray(ref_raw[finite], dtype=np.float64)
    t_eff = int(b_vec.size)
    if t_eff < 4:
        return {name: 1.0 for name in names}
    std_b = float(np.std(b_vec, ddof=1))
    if not math.isfinite(std_b) or std_b <= 1e-12:
        return {name: 1.0 for name in names}

    b_len = min(max(1, int(block_len)), max(1, t_eff // 2))
    n_reps = int(n_boot)
    n_blocks = math.ceil(t_eff / b_len)
    t_tilde = n_blocks * b_len
    lag_l = min(b_len, t_eff - 1)

    t_obs = np.full(s_cnt, -np.inf, dtype=np.float64)
    active_flags = np.zeros(s_cnt, dtype=bool)
    delta_raw = np.zeros(s_cnt, dtype=np.float64)
    v_mats: list[np.ndarray | None] = [None] * s_cnt

    for idx, arr_full in enumerate(cand_arrays):
        a_vec = np.ascontiguousarray(arr_full[finite], dtype=np.float64)
        std_a = float(np.std(a_vec, ddof=1))
        if not math.isfinite(std_a) or std_a <= 1e-12 or np.allclose(a_vec, b_vec, rtol=0.0, atol=1e-15):
            continue
        v_mat = np.column_stack([a_vec, b_vec, a_vec * a_vec, b_vec * b_vec])  # [T, 4]
        nu_hat = np.mean(v_mat, axis=0)
        mu_a, mu_b, gam_a, gam_b = float(nu_hat[0]), float(nu_hat[1]), float(nu_hat[2]), float(nu_hat[3])
        var_a = gam_a - mu_a * mu_a
        var_b = gam_b - mu_b * mu_b
        if var_a <= 1e-24 or var_b <= 1e-24:
            continue
        d_raw = mu_a / math.sqrt(var_a) - mu_b / math.sqrt(var_b)
        if not math.isfinite(d_raw) or abs(d_raw) <= 1e-15:
            continue
        va_15 = var_a**1.5
        vb_15 = var_b**1.5
        grad_f = np.array([gam_a / va_15, -gam_b / vb_15, -0.5 * mu_a / va_15, 0.5 * mu_b / vb_15], dtype=np.float64)
        g = (v_mat - nu_hat[None, :]) @ grad_f
        psi_obs = float(np.dot(g, g)) / float(t_eff)
        for j in range(1, lag_l + 1):
            w_j = 1.0 - float(j) / float(lag_l + 1)
            psi_obs += 2.0 * w_j * (float(np.dot(g[j:], g[:-j])) / float(t_eff))
        se_obs = math.sqrt(max(psi_obs, 0.0) / float(t_eff))
        if not math.isfinite(se_obs) or se_obs <= 1e-15:
            continue
        t_obs[idx] = (d_raw / se_obs) if one_sided else (abs(d_raw) / se_obs)
        delta_raw[idx] = d_raw
        active_flags[idx] = True
        v_mats[idx] = v_mat

    if not np.any(active_flags):
        return {name: 1.0 for name in names}

    rng = np.random.default_rng(int(seed))
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    t_star = np.zeros((n_reps, s_cnt), dtype=np.float64)
    chunk_size = max(1, min(n_reps, 250))

    for start_m in range(0, n_reps, chunk_size):
        end_m = min(n_reps, start_m + chunk_size)
        m_chunk = end_m - start_m
        starts = rng.integers(0, t_eff, size=(m_chunk, n_blocks), dtype=np.int64)
        idx_blk = (starts[:, :, None] + offsets) % t_eff  # [m_chunk, K, b_len]
        for s_idx in range(s_cnt):
            if not active_flags[s_idx]:
                continue
            vm = v_mats[s_idx]
            assert vm is not None
            v_blk = vm[idx_blk]  # [m_chunk, K, b_len, 4]
            nu_star = np.mean(v_blk, axis=(1, 2))
            mu_a_s = nu_star[:, 0]
            mu_b_s = nu_star[:, 1]
            gam_a_s = nu_star[:, 2]
            gam_b_s = nu_star[:, 3]
            var_a_s = gam_a_s - mu_a_s * mu_a_s
            var_b_s = gam_b_s - mu_b_s * mu_b_s
            safe_va_s = np.maximum(var_a_s, 1e-24)
            safe_vb_s = np.maximum(var_b_s, 1e-24)
            d_star = mu_a_s / np.sqrt(safe_va_s) - mu_b_s / np.sqrt(safe_vb_s)
            va_s_15 = safe_va_s**1.5
            vb_s_15 = safe_vb_s**1.5
            grad_star = np.column_stack(
                [gam_a_s / va_s_15, -gam_b_s / vb_s_15, -0.5 * mu_a_s / va_s_15, 0.5 * mu_b_s / vb_s_15]
            )
            block_sums = np.sum(v_blk - nu_star[:, None, None, :], axis=2) / math.sqrt(float(b_len))
            eta_mk = np.einsum("mkc,mc->mk", block_sums, grad_star)
            psi_star = np.mean(eta_mk * eta_mk, axis=1)
            se_star = np.sqrt(np.maximum(psi_star, 0.0) / float(t_tilde))
            valid_m = (var_a_s > 1e-24) & (var_b_s > 1e-24) & (se_star > 1e-15) & np.isfinite(se_star)
            centered_diff = (d_star - delta_raw[s_idx]) if one_sided else np.abs(d_star - delta_raw[s_idx])
            t_star[start_m:end_m, s_idx] = np.where(
                valid_m,
                centered_diff / np.maximum(se_star, 1e-15),
                t_obs[s_idx],
            )

    order = np.argsort(-t_obs)
    out: dict[str, float] = {}
    running_max_p = 0.0
    for pos, s_idx in enumerate(order.tolist()):
        if not active_flags[s_idx]:
            p_adj = 1.0
        else:
            rem_idx = [int(r) for r in order[pos:].tolist() if active_flags[int(r)]]
            max_star = np.max(t_star[:, rem_idx], axis=1)
            exceed = int(np.sum(max_star >= t_obs[s_idx] - 1e-12))
            p_raw = float((1 + exceed) / (n_reps + 1))
            running_max_p = max(running_max_p, p_raw)
            p_adj = float(np.clip(running_max_p, 0.0, 1.0))
        out[names[s_idx]] = p_adj
    return out


def romano_wolf_stepdown_pairs(
    pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    block_len: int = 10,
    n_boot: int = 5000,
    seed: int = 42,
    alternative: Literal["two-sided", "greater"] = "greater",
) -> dict[str, dict[str, float]]:
    """Romano & Wolf (2005, 2016) studentized stepdown FWER test across arbitrary paired ``(label, ret_a, ret_b)``.

    Shares identical circular block-bootstrap start indices across all pairs.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', got {alternative!r}")
    if not pairs:
        return {}
    one_sided = alternative == "greater"
    n_pairs = len(pairs)
    names = [str(p[0]) for p in pairs]
    a_list = [np.asarray(p[1], dtype=np.float64) for p in pairs]
    b_list = [np.asarray(p[2], dtype=np.float64) for p in pairs]
    t_len = int(a_list[0].size)
    for lbl, aa, bb in zip(names, a_list, b_list, strict=True):
        if aa.ndim != 1 or bb.ndim != 1 or aa.shape != (t_len,) or bb.shape != (t_len,):
            raise ValueError(f"Pair {lbl!r} must be matching 1D arrays of length {t_len}, got {aa.shape} vs {bb.shape}")

    if t_len < 4 or int(n_boot) < 1:
        return {
            lbl: {"delta_sharpe": 0.0, "t_stat": 0.0, "p_raw": 1.0, "p_rw": 1.0, "step_rank": float(i + 1)}
            for i, lbl in enumerate(names)
        }

    finite = np.ones(t_len, dtype=bool)
    for aa, bb in zip(a_list, b_list, strict=True):
        finite = finite & np.isfinite(aa) & np.isfinite(bb)
    t_eff = int(np.sum(finite))
    if t_eff < 4:
        return {
            lbl: {"delta_sharpe": 0.0, "t_stat": 0.0, "p_raw": 1.0, "p_rw": 1.0, "step_rank": float(i + 1)}
            for i, lbl in enumerate(names)
        }

    b_len = min(max(1, int(block_len)), max(1, t_eff // 2))
    n_reps = int(n_boot)
    n_blocks = math.ceil(t_eff / b_len)
    t_tilde = n_blocks * b_len
    lag_l = min(b_len, t_eff - 1)

    t_obs = np.full(n_pairs, -np.inf, dtype=np.float64)
    delta_sr = np.zeros(n_pairs, dtype=np.float64)
    delta_raw = np.zeros(n_pairs, dtype=np.float64)
    active_flags = np.zeros(n_pairs, dtype=bool)
    v_mats: list[np.ndarray | None] = [None] * n_pairs

    for idx, (aa_full, bb_full) in enumerate(zip(a_list, b_list, strict=True)):
        a_vec = np.ascontiguousarray(aa_full[finite], dtype=np.float64)
        b_vec = np.ascontiguousarray(bb_full[finite], dtype=np.float64)
        std_a = float(np.std(a_vec, ddof=1))
        std_b = float(np.std(b_vec, ddof=1))
        if (
            not math.isfinite(std_a)
            or not math.isfinite(std_b)
            or std_a <= 1e-12
            or std_b <= 1e-12
            or np.allclose(a_vec, b_vec, rtol=0.0, atol=1e-15)
        ):
            continue
        delta_sr[idx] = float(_SQRT_252 * (float(np.mean(a_vec)) / std_a - float(np.mean(b_vec)) / std_b))
        v_mat = np.column_stack([a_vec, b_vec, a_vec * a_vec, b_vec * b_vec])
        nu_hat = np.mean(v_mat, axis=0)
        mu_a, mu_b, gam_a, gam_b = float(nu_hat[0]), float(nu_hat[1]), float(nu_hat[2]), float(nu_hat[3])
        var_a = gam_a - mu_a * mu_a
        var_b = gam_b - mu_b * mu_b
        if var_a <= 1e-24 or var_b <= 1e-24:
            continue
        d_raw = mu_a / math.sqrt(var_a) - mu_b / math.sqrt(var_b)
        if not math.isfinite(d_raw) or abs(d_raw) <= 1e-15:
            continue
        va_15 = var_a**1.5
        vb_15 = var_b**1.5
        grad_f = np.array([gam_a / va_15, -gam_b / vb_15, -0.5 * mu_a / va_15, 0.5 * mu_b / vb_15], dtype=np.float64)
        g = (v_mat - nu_hat[None, :]) @ grad_f
        psi_obs = float(np.dot(g, g)) / float(t_eff)
        for j in range(1, lag_l + 1):
            w_j = 1.0 - float(j) / float(lag_l + 1)
            psi_obs += 2.0 * w_j * (float(np.dot(g[j:], g[:-j])) / float(t_eff))
        se_obs = math.sqrt(max(psi_obs, 0.0) / float(t_eff))
        if not math.isfinite(se_obs) or se_obs <= 1e-15:
            continue
        t_obs[idx] = (d_raw / se_obs) if one_sided else (abs(d_raw) / se_obs)
        delta_raw[idx] = d_raw
        active_flags[idx] = True
        v_mats[idx] = v_mat

    if not np.any(active_flags):
        return {
            lbl: {
                "delta_sharpe": float(delta_sr[i]),
                "t_stat": 0.0,
                "p_raw": 1.0,
                "p_rw": 1.0,
                "step_rank": float(i + 1),
            }
            for i, lbl in enumerate(names)
        }

    rng = np.random.default_rng(int(seed))
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    t_star = np.zeros((n_reps, n_pairs), dtype=np.float64)
    chunk_size = max(1, min(n_reps, 250))

    for start_m in range(0, n_reps, chunk_size):
        end_m = min(n_reps, start_m + chunk_size)
        m_chunk = end_m - start_m
        starts = rng.integers(0, t_eff, size=(m_chunk, n_blocks), dtype=np.int64)
        idx_blk = (starts[:, :, None] + offsets) % t_eff
        for s_idx in range(n_pairs):
            if not active_flags[s_idx]:
                continue
            vm = v_mats[s_idx]
            assert vm is not None
            v_blk = vm[idx_blk]
            nu_star = np.mean(v_blk, axis=(1, 2))
            mu_a_s = nu_star[:, 0]
            mu_b_s = nu_star[:, 1]
            gam_a_s = nu_star[:, 2]
            gam_b_s = nu_star[:, 3]
            var_a_s = gam_a_s - mu_a_s * mu_a_s
            var_b_s = gam_b_s - mu_b_s * mu_b_s
            safe_va_s = np.maximum(var_a_s, 1e-24)
            safe_vb_s = np.maximum(var_b_s, 1e-24)
            d_star = mu_a_s / np.sqrt(safe_va_s) - mu_b_s / np.sqrt(safe_vb_s)
            va_s_15 = safe_va_s**1.5
            vb_s_15 = safe_vb_s**1.5
            grad_star = np.column_stack(
                [gam_a_s / va_s_15, -gam_b_s / vb_s_15, -0.5 * mu_a_s / va_s_15, 0.5 * mu_b_s / vb_s_15]
            )
            block_sums = np.sum(v_blk - nu_star[:, None, None, :], axis=2) / math.sqrt(float(b_len))
            eta_mk = np.einsum("mkc,mc->mk", block_sums, grad_star)
            psi_star = np.mean(eta_mk * eta_mk, axis=1)
            se_star = np.sqrt(np.maximum(psi_star, 0.0) / float(t_tilde))
            valid_m = (var_a_s > 1e-24) & (var_b_s > 1e-24) & (se_star > 1e-15) & np.isfinite(se_star)
            centered_diff = (d_star - delta_raw[s_idx]) if one_sided else np.abs(d_star - delta_raw[s_idx])
            t_star[start_m:end_m, s_idx] = np.where(
                valid_m,
                centered_diff / np.maximum(se_star, 1e-15),
                t_obs[s_idx],
            )

    order = np.argsort(-t_obs)
    out: dict[str, dict[str, float]] = {}
    running_max_p = 0.0
    for pos, s_idx in enumerate(order.tolist()):
        if not active_flags[s_idx]:
            p_raw_single = 1.0
            p_adj = 1.0
            t_val = 0.0
        else:
            t_val = float(t_obs[s_idx])
            exceed_single = int(np.sum(t_star[:, s_idx] >= t_val - 1e-12))
            p_raw_single = float(np.clip((1 + exceed_single) / (n_reps + 1), 0.0, 1.0))
            rem_idx = [int(r) for r in order[pos:].tolist() if active_flags[int(r)]]
            max_star = np.max(t_star[:, rem_idx], axis=1)
            exceed = int(np.sum(max_star >= t_val - 1e-12))
            p_tilde = float((1 + exceed) / (n_reps + 1))
            running_max_p = max(running_max_p, p_tilde, p_raw_single)
            p_adj = float(np.clip(running_max_p, 0.0, 1.0))
        out[names[s_idx]] = {
            "delta_sharpe": float(delta_sr[s_idx]),
            "t_stat": t_val,
            "p_raw": p_raw_single,
            "p_rw": p_adj,
            "step_rank": float(pos + 1),
        }
    return out


def _as_float64(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return np.ascontiguousarray(arr.detach().cpu().numpy(), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_bool_mask(mask: np.ndarray | torch.Tensor | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    out = np.ascontiguousarray(arr, dtype=bool)
    if out.shape != shape:
        raise ValueError(f"Expected valid_mask shape {shape}, got {out.shape}")
    return out


def ledoit_wolf_sharpe_bootstrap_pvalue(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    block_len: int = 10,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Studentized circular block bootstrap test for annualized Sharpe difference (Ledoit & Wolf, 2008, Sec. 3.2).

    Parameters
    ----------
    ret_a, ret_b:
        Paired 1D daily excess return arrays ``[T]``.
    block_len:
        Circular block length ``b >= 1`` (clamped to ``[1, max(1, T // 2)]`` so ``K >= 2`` blocks).
    n_boot:
        Number of circular block bootstrap replications.
    seed:
        Deterministic PRNG seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[float, float]
        ``(delta_sharpe_annualized, p_value_two_sided)`` where ``p_value_two_sided`` lies in ``(0, 1]``.
        Returns ``(0.0, 1.0)`` safely when ``T < 4`` or either series has near-zero variance.
    """
    a_raw = np.asarray(ret_a, dtype=np.float64)
    b_raw = np.asarray(ret_b, dtype=np.float64)
    if a_raw.ndim != 1 or b_raw.ndim != 1 or a_raw.shape != b_raw.shape:
        raise ValueError(f"ret_a and ret_b must be matching 1D arrays, got {a_raw.shape} vs {b_raw.shape}")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = np.ascontiguousarray(a_raw[finite], dtype=np.float64)
    b = np.ascontiguousarray(b_raw[finite], dtype=np.float64)
    t_len = int(a.size)
    if t_len < 4:
        return 0.0, 1.0

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    if not math.isfinite(std_a) or not math.isfinite(std_b) or std_a <= 1e-12 or std_b <= 1e-12:
        return 0.0, 1.0
    if np.allclose(a, b, rtol=0.0, atol=1e-15):
        return 0.0, 1.0

    sr_a = _SQRT_252 * (float(np.mean(a)) / std_a)
    sr_b = _SQRT_252 * (float(np.mean(b)) / std_b)
    delta_obs = float(sr_a - sr_b)
    if not math.isfinite(delta_obs) or abs(delta_obs) <= 1e-15:
        return 0.0, 1.0

    v_mat = np.column_stack([a, b, a * a, b * b])  # [T, 4]
    nu_hat = np.mean(v_mat, axis=0)
    mu_a, mu_b, gam_a, gam_b = float(nu_hat[0]), float(nu_hat[1]), float(nu_hat[2]), float(nu_hat[3])
    var_a = gam_a - mu_a * mu_a
    var_b = gam_b - mu_b * mu_b
    if var_a <= 1e-24 or var_b <= 1e-24:
        return 0.0, 1.0

    delta_raw = mu_a / math.sqrt(var_a) - mu_b / math.sqrt(var_b)
    if not math.isfinite(delta_raw) or abs(delta_raw) <= 1e-15:
        return 0.0, 1.0

    va_15 = var_a**1.5
    vb_15 = var_b**1.5
    grad_f = np.array(
        [
            gam_a / va_15,
            -gam_b / vb_15,
            -0.5 * mu_a / va_15,
            0.5 * mu_b / vb_15,
        ],
        dtype=np.float64,
    )

    b_len = min(max(1, int(block_len)), max(1, t_len // 2))
    n_reps = int(n_boot)
    n_blocks = math.ceil(t_len / b_len)
    t_tilde = n_blocks * b_len

    lag_l = min(b_len, t_len - 1)
    g = (v_mat - nu_hat[None, :]) @ grad_f  # [T]
    psi_obs = float(np.dot(g, g)) / float(t_len)
    for j in range(1, lag_l + 1):
        w_j = 1.0 - float(j) / float(lag_l + 1)
        psi_obs += 2.0 * w_j * (float(np.dot(g[j:], g[:-j])) / float(t_len))
    se_obs = math.sqrt(max(psi_obs, 0.0) / float(t_len))

    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, t_len, size=(n_reps, n_blocks), dtype=np.int64)
    idx_blk = (starts[:, :, None] + np.arange(b_len, dtype=np.int64)[None, None, :]) % t_len  # [M, K, b_len]

    v_blk = v_mat[idx_blk]  # [M, K, b_len, 4]
    nu_star = np.mean(v_blk, axis=(1, 2))  # [M, 4]
    mu_a_s = nu_star[:, 0]
    mu_b_s = nu_star[:, 1]
    gam_a_s = nu_star[:, 2]
    gam_b_s = nu_star[:, 3]
    var_a_s = gam_a_s - mu_a_s * mu_a_s
    var_b_s = gam_b_s - mu_b_s * mu_b_s

    safe_va_s = np.maximum(var_a_s, 1e-24)
    safe_vb_s = np.maximum(var_b_s, 1e-24)
    delta_star = mu_a_s / np.sqrt(safe_va_s) - mu_b_s / np.sqrt(safe_vb_s)

    va_s_15 = safe_va_s**1.5
    vb_s_15 = safe_vb_s**1.5
    grad_star = np.column_stack(
        [
            gam_a_s / va_s_15,
            -gam_b_s / vb_s_15,
            -0.5 * mu_a_s / va_s_15,
            0.5 * mu_b_s / vb_s_15,
        ]
    )  # [M, 4]

    block_sums = np.sum(v_blk - nu_star[:, None, None, :], axis=2) / math.sqrt(float(b_len))  # [M, K, 4]
    eta_mk = np.einsum("mkc,mc->mk", block_sums, grad_star)  # [M, K]
    psi_star = np.mean(eta_mk * eta_mk, axis=1)  # [M]
    se_star = np.sqrt(np.maximum(psi_star, 0.0) / float(t_tilde))  # [M]

    if not math.isfinite(se_obs) or se_obs <= 1e-15:
        valid_unstud = (var_a_s > 1e-24) & (var_b_s > 1e-24) & np.isfinite(delta_star)
        diff_unstud = np.where(valid_unstud, np.abs(delta_star - delta_raw), abs(delta_raw))
        exceed = int(np.sum(diff_unstud >= abs(delta_raw) - 1e-12))
    else:
        d_obs = abs(delta_raw) / se_obs
        valid_m = (var_a_s > 1e-24) & (var_b_s > 1e-24) & (se_star > 1e-15) & np.isfinite(se_star)
        d_star = np.where(valid_m, np.abs(delta_star - delta_raw) / np.maximum(se_star, 1e-15), d_obs)
        exceed = int(np.sum(d_star >= d_obs - 1e-12))

    pval = float((1 + exceed) / (n_reps + 1))
    return delta_obs, float(np.clip(pval, 0.0, 1.0))


def extract_daily_simple_returns(
    targets: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract 1-day simple returns ``expm1(clip(targets[:, :, 0], -5, 5))`` masked to ``0.0`` on invalid cells."""
    arr = _as_float64(targets)
    if arr.ndim != 3 or arr.shape[2] < 1:
        raise ValueError(f"Expected 3D targets [T, N, H>=1], got shape {arr.shape}")
    t_len, n_assets, _ = arr.shape

    r_log_1d = arr[:, :, 0]
    finite = np.isfinite(r_log_1d)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != (t_len, n_assets):
            raise ValueError(f"Expected valid_mask shape {(t_len, n_assets)}, got {vm.shape}")
        tradable = finite & vm
    else:
        tradable = finite

    clipped = np.clip(np.where(tradable, r_log_1d, 0.0), -5.0, 5.0)
    daily_ret = np.where(tradable, np.expm1(clipped), 0.0)
    assert daily_ret.shape == (t_len, n_assets)
    return np.ascontiguousarray(daily_ret, dtype=np.float64)


def build_causal_forecast_h_repr(
    stage1_out: Stage1Output,
    sigma_bar: np.ndarray,
    *,
    funnel_weights: np.ndarray,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    alpha: float = 0.10,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Build deterministic point-in-time ``[T, N, 4]`` embeddings from ``(q_50, sigma_bar, upper_spread, lower_spread)``.

    Each time step ``t`` depends exclusively on step ``t``'s Stage 1 forecast quantiles and scale ``sigma_bar[t]``
    (zero temporal lookahead across rows).
    """
    q_hat = _as_float64(stage1_out.q_hat)
    if q_hat.ndim != 4:
        raise ValueError(f"Expected 4D q_hat [T, N, H, Q], got {q_hat.shape}")
    t_len, n_assets, h_len, q_len = q_hat.shape
    sb = np.asarray(sigma_bar, dtype=np.float64)
    if sb.shape != (t_len, n_assets):
        raise ValueError(f"Expected sigma_bar shape {(t_len, n_assets)}, got {sb.shape}")

    taus = np.asarray(tuple(float(q) for q in quantiles), dtype=np.float64)
    if taus.shape != (q_len,):
        raise ValueError(f"quantiles length {taus.size} != Q={q_len}")

    w = np.asarray(funnel_weights, dtype=np.float64)
    if w.shape != (h_len,):
        raise ValueError(f"funnel_weights shape {w.shape} != ({h_len},)")

    idx_med = int(np.argmin(np.abs(taus - 0.50)))
    idx_low = int(np.argmin(np.abs(taus - 0.5 * float(alpha))))
    idx_high = int(np.argmin(np.abs(taus - (1.0 - 0.5 * float(alpha)))))

    q_clean = np.where(np.isfinite(q_hat), q_hat, 0.0)
    q50_fun = np.tensordot(q_clean[:, :, :, idx_med], w, axes=([2], [0]))  # [T, N]
    q_low_fun = np.tensordot(q_clean[:, :, :, idx_low], w, axes=([2], [0]))  # [T, N]
    q_high_fun = np.tensordot(q_clean[:, :, :, idx_high], w, axes=([2], [0]))  # [T, N]

    sb_safe = np.maximum(np.where(np.isfinite(sb), sb, float(sigma_floor)), float(sigma_floor))
    upper_spread = np.maximum(q_high_fun - q50_fun, 0.0)
    lower_spread = np.maximum(q50_fun - q_low_fun, 0.0)

    # Scale-normalized point-in-time features keep O(1) conditioning for detached-radius LoRA gradients.
    cs_mean_sb = np.maximum(np.mean(sb_safe, axis=1, keepdims=True), float(sigma_floor))
    feat_q50 = np.clip(q50_fun / sb_safe, -10.0, 10.0)
    feat_sig = np.clip(sb_safe / cs_mean_sb, 0.0, 10.0)
    feat_up = np.clip(upper_spread / sb_safe, 0.0, 10.0)
    feat_down = np.clip(lower_spread / sb_safe, 0.0, 10.0)

    h_repr = np.stack([feat_q50, feat_sig, feat_up, feat_down], axis=-1)
    assert h_repr.shape == (t_len, n_assets, 4)
    return np.ascontiguousarray(h_repr, dtype=np.float64)


def solve_calibration_portfolio_step(
    step: ConformalSetStep,
    cov: WoodburyFactorCovariance,
    mu_bar_t: np.ndarray,
    *,
    active_mask_t: np.ndarray,
    cfg: Stage2Config,
    w_prev: np.ndarray | None = None,
    mode_override: SOCPMode | None = None,
    lambda_tc: float = 0.0,
    lambda_div: float = 0.0,
    tau_risk: float | None = None,
    tol: float | None = None,
    max_iter: int | None = None,
    init_w: np.ndarray | None = None,
) -> SOCPSolveResult:
    """Solve the Stage 2 portfolio problem corresponding to a ``ConformalSetStep`` (ellipsoid, box, or Markowitz)."""
    resolved_mode: SOCPMode
    if mode_override is not None:
        resolved_mode = mode_override
    elif step.cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
        resolved_mode = "box_lp"
    else:
        resolved_mode = "socp"

    backend = cast(SolverBackend, cfg.solver_backend)
    return solve_smooth_socp(
        mu_eff=mu_bar_t,
        factor_f=cov.factor_loadings_f,
        diag_d=cov.diag_d,
        radius=max(float(step.radius), 0.0),
        active_mask=active_mask_t,
        w_prev=w_prev,
        eps_w=cfg.eps_w,
        eps_tc=cfg.eps_tc,
        lambda_tc=float(lambda_tc),
        lambda_div=float(lambda_div),
        tau_risk=tau_risk,
        c_min=cfg.c_min,
        mode=resolved_mode,
        box_lower=step.box_lower if resolved_mode == "box_lp" else None,
        markowitz_risk_aversion=cfg.markowitz_risk_aversion,
        backend=backend,
        tol=cfg.solver_tol if tol is None else float(tol),
        max_iter=cfg.solver_max_iter if max_iter is None else int(max_iter),
        init_w=init_w,
        w_max=cfg.w_max,
    )


def _resolve_effective_tau_risk(cfg: Stage2Config) -> float:
    """Resolve ``Port-4``/``Port-5`` risk budget across ``joint`` vs. ``projected_1d`` radius modes."""
    if cfg.radius_mode == "joint" or not math.isclose(cfg.tau_risk, 0.035, rel_tol=0.0, abs_tol=1e-12):
        return float(cfg.tau_risk)
    return float(cfg.projected_tau_risk)


@dataclasses.dataclass(frozen=True)
class _RebalanceDecision:
    """Pre-cost rebalance decision at global index ``t`` for fast multi-cost MTM evaluation."""

    step_idx: int
    weights_simplex: np.ndarray  # [N]
    leverage_c: float
    radius: float
    alpha_t: float
    expected_return: float
    ellipsoid_sigma: float
    worst_case_loss: float
    solver_ms: float
    covered_joint: bool | None
    covered_portfolio_bound: bool | None
    joint_radius: float = 0.0
    alpha_saturated: bool = False


def _simulate_daily_mtm_with_terminal(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    rf_daily: np.ndarray | None = None,
    execution_lag_bars: int = 0,
    initial_weights_risky: np.ndarray | None = None,
    initial_cash_weight: float | None = None,
    delisting_events: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]:
    """Propagate daily MTM drifted weights and return ``(net_returns, step_outputs, term_risky, term_cash)``."""
    ret_test = np.asarray(daily_ret_test, dtype=np.float64)
    if ret_test.ndim != 2 or ret_test.shape[0] == 0 or ret_test.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D daily_ret_test [T_test, N], got {ret_test.shape}")
    t_test, n_assets = ret_test.shape
    h_reb = int(rebalance_every)
    if h_reb < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every}")
    if float(cost_bps) < 0.0 or not math.isfinite(float(cost_bps)):
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps}")
    exec_lag = int(execution_lag_bars)
    if exec_lag not in (0, 1):
        raise ValueError(f"execution_lag_bars must be 0 or 1, got {execution_lag_bars}")

    rf_vec = _resolve_rf_daily_vec(t_test, risk_free_annual, rf_daily)
    net_returns = np.zeros(t_test, dtype=np.float64)
    step_outputs: list[PortfolioStepOutput] = []

    if initial_weights_risky is not None:
        init_risky = np.asarray(initial_weights_risky, dtype=np.float64)
        if init_risky.shape != (n_assets,):
            raise ValueError(f"Expected initial_weights_risky shape ({n_assets},), got {init_risky.shape}")
        if not np.all(np.isfinite(init_risky)):
            raise ValueError("initial_weights_risky must contain finite values")
        w_hold_risky = np.ascontiguousarray(init_risky, dtype=np.float64).copy()
        w_hold_cash = (
            float(1.0 - float(np.sum(w_hold_risky)))
            if initial_cash_weight is None
            else float(initial_cash_weight)
        )
    else:
        # Start in 100% cash immediately prior to the first Test rebalance on Fold 1.
        w_hold_risky = np.zeros(n_assets, dtype=np.float64)
        w_hold_cash = 1.0 if initial_cash_weight is None else float(initial_cash_weight)
    if not math.isfinite(w_hold_cash):
        raise ValueError(f"initial_cash_weight must be finite, got {initial_cash_weight}")

    delist_on_exit_bar: dict[int, list[tuple[int, float]]] = {}
    if delisting_events:
        for ev in delisting_events:
            ex_b = int(ev["exit_bar"])
            ap_b = int(ev.get("applied_bar", ex_b))
            hc_ev = float(ev["haircut"])
            if ap_b == ex_b and hc_ev != 0.0:
                delist_on_exit_bar.setdefault(ex_b, []).append((int(ev["asset_idx"]), hc_ev))

    if exec_lag == 0:
        for dec_idx, dec in enumerate(decisions):
            local_t = int(dec.step_idx) - int(test_start_idx)
            if not (0 <= local_t < t_test):
                raise ValueError(
                    f"Decision step_idx={dec.step_idx} outside Test slice [{test_start_idx}, {test_start_idx + t_test})"
                )

            w_simplex = np.asarray(dec.weights_simplex, dtype=np.float64)
            assert w_simplex.shape == (n_assets,)
            c_t = float(np.clip(dec.leverage_c, 0.0, 1.0))
            w_risky_t = np.ascontiguousarray(c_t * w_simplex, dtype=np.float64)
            w_cash_t = float(1.0 - c_t)

            # Settle terminal delisting haircuts when a permanent exit lands directly on a rebalance bar.
            delist_loss = 0.0
            if local_t in delist_on_exit_bar:
                for k_ev, hc_ev in delist_on_exit_bar[local_t]:
                    if 0 <= k_ev < n_assets and w_hold_risky[k_ev] > 0.0 and w_risky_t[k_ev] == 0.0:
                        delist_loss += float(w_hold_risky[k_ev]) * (-hc_ev)

            two_way_risky = float(np.sum(np.abs(w_risky_t - w_hold_risky)))
            one_way_to = float(0.5 * (two_way_risky + abs(w_cash_t - w_hold_cash)))
            tc = float(cost_bps) * 1e-4 * two_way_risky

            sum_sq = float(np.sum(w_simplex * w_simplex))
            n_eff = float(1.0 / sum_sq) if sum_sq > 1e-12 else 0.0

            step_outputs.append(
                PortfolioStepOutput(
                    step_idx=int(dec.step_idx),
                    weights_simplex=w_simplex,
                    leverage_c=c_t,
                    weights_risky=w_risky_t,
                    cash_weight=w_cash_t,
                    radius=float(dec.radius),
                    alpha_t=float(dec.alpha_t),
                    expected_return=float(dec.expected_return),
                    ellipsoid_sigma=float(dec.ellipsoid_sigma),
                    worst_case_loss=float(dec.worst_case_loss),
                    one_way_turnover=one_way_to,
                    n_eff=n_eff,
                    solver_ms=float(dec.solver_ms),
                    covered_joint=dec.covered_joint,
                    covered_portfolio_bound=dec.covered_portfolio_bound,
                )
            )

            w_cur_risky = w_risky_t.copy()
            w_cur_cash = w_cash_t
            next_start = (
                int(decisions[dec_idx + 1].step_idx) - int(test_start_idx)
                if dec_idx + 1 < len(decisions)
                else t_test
            )
            end_local = min(next_start, t_test)
            for d_local in range(local_t, end_local):
                r_d = ret_test[d_local]
                r_f_d = float(rf_vec[d_local])
                r_p_gross = float(np.dot(w_cur_risky, r_d) + w_cur_cash * r_f_d)
                r_p_net = (r_p_gross - tc - delist_loss) if d_local == local_t else r_p_gross
                net_returns[d_local] = r_p_net

                denom = max(1.0 + r_p_gross, 1e-8)
                w_cur_risky = w_cur_risky * (1.0 + r_d) / denom
                w_cur_cash = w_cur_cash * (1.0 + r_f_d) / denom

            w_hold_risky = w_cur_risky
            w_hold_cash = w_cur_cash
    else:
        # T+1 close execution: decision made at close of local_t executes for returns starting at local_t + 1.
        filled_until = 0
        for dec_idx, dec in enumerate(decisions):
            local_t = int(dec.step_idx) - int(test_start_idx)
            if not (0 <= local_t < t_test):
                raise ValueError(
                    f"Decision step_idx={dec.step_idx} outside Test slice [{test_start_idx}, {test_start_idx + t_test})"
                )
            exec_start = local_t + 1
            # Drift prior holdings through bar local_t (inclusive) before executing the rebalance at exec_start.
            for d_local in range(filled_until, min(exec_start, t_test)):
                r_d = ret_test[d_local]
                r_f_d = float(rf_vec[d_local])
                r_p_gross = float(np.dot(w_hold_risky, r_d) + w_hold_cash * r_f_d)
                net_returns[d_local] = r_p_gross
                denom = max(1.0 + r_p_gross, 1e-8)
                w_hold_risky = w_hold_risky * (1.0 + r_d) / denom
                w_hold_cash = w_hold_cash * (1.0 + r_f_d) / denom
            filled_until = min(exec_start, t_test)

            w_simplex = np.asarray(dec.weights_simplex, dtype=np.float64)
            assert w_simplex.shape == (n_assets,)
            c_t = float(np.clip(dec.leverage_c, 0.0, 1.0))
            w_risky_t = np.ascontiguousarray(c_t * w_simplex, dtype=np.float64)
            w_cash_t = float(1.0 - c_t)

            # Settle terminal delisting haircuts when a permanent exit lands directly on the T+1 execution bar.
            delist_loss = 0.0
            if exec_start in delist_on_exit_bar:
                for k_ev, hc_ev in delist_on_exit_bar[exec_start]:
                    if 0 <= k_ev < n_assets and w_hold_risky[k_ev] > 0.0 and w_risky_t[k_ev] == 0.0:
                        delist_loss += float(w_hold_risky[k_ev]) * (-hc_ev)

            two_way_risky = float(np.sum(np.abs(w_risky_t - w_hold_risky)))
            one_way_to = float(0.5 * (two_way_risky + abs(w_cash_t - w_hold_cash)))
            tc = float(cost_bps) * 1e-4 * two_way_risky

            sum_sq = float(np.sum(w_simplex * w_simplex))
            n_eff = float(1.0 / sum_sq) if sum_sq > 1e-12 else 0.0

            step_outputs.append(
                PortfolioStepOutput(
                    step_idx=int(dec.step_idx),
                    weights_simplex=w_simplex,
                    leverage_c=c_t,
                    weights_risky=w_risky_t,
                    cash_weight=w_cash_t,
                    radius=float(dec.radius),
                    alpha_t=float(dec.alpha_t),
                    expected_return=float(dec.expected_return),
                    ellipsoid_sigma=float(dec.ellipsoid_sigma),
                    worst_case_loss=float(dec.worst_case_loss),
                    one_way_turnover=one_way_to,
                    n_eff=n_eff,
                    solver_ms=float(dec.solver_ms),
                    covered_joint=dec.covered_joint,
                    covered_portfolio_bound=dec.covered_portfolio_bound,
                )
            )

            if exec_start < t_test:
                w_cur_risky = w_risky_t.copy()
                w_cur_cash = w_cash_t
                next_exec = (
                    (int(decisions[dec_idx + 1].step_idx) - int(test_start_idx) + 1)
                    if dec_idx + 1 < len(decisions)
                    else t_test
                )
                end_local = min(next_exec, t_test)
                for d_local in range(exec_start, end_local):
                    r_d = ret_test[d_local]
                    r_f_d = float(rf_vec[d_local])
                    r_p_gross = float(np.dot(w_cur_risky, r_d) + w_cur_cash * r_f_d)
                    r_p_net = (r_p_gross - tc - delist_loss) if d_local == exec_start else r_p_gross
                    net_returns[d_local] = r_p_net
                    denom = max(1.0 + r_p_gross, 1e-8)
                    w_cur_risky = w_cur_risky * (1.0 + r_d) / denom
                    w_cur_cash = w_cur_cash * (1.0 + r_f_d) / denom
                w_hold_risky = w_cur_risky
                w_hold_cash = w_cur_cash
                filled_until = end_local

        for d_local in range(filled_until, t_test):
            r_d = ret_test[d_local]
            r_f_d = float(rf_vec[d_local])
            r_p_gross = float(np.dot(w_hold_risky, r_d) + w_hold_cash * r_f_d)
            net_returns[d_local] = r_p_gross
            denom = max(1.0 + r_p_gross, 1e-8)
            w_hold_risky = w_hold_risky * (1.0 + r_d) / denom
            w_hold_cash = w_hold_cash * (1.0 + r_f_d) / denom

    assert net_returns.shape == (t_test,)
    assert w_hold_risky.shape == (n_assets,)
    return (
        net_returns,
        step_outputs,
        np.ascontiguousarray(w_hold_risky, dtype=np.float64),
        float(w_hold_cash),
    )


@overload
def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    rf_daily: np.ndarray | None = ...,
    execution_lag_bars: int = ...,
    initial_weights_risky: np.ndarray | None = ...,
    initial_cash_weight: float | None = ...,
    return_terminal_holdings: Literal[False] = ...,
) -> tuple[np.ndarray, list[PortfolioStepOutput]]: ...


@overload
def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    rf_daily: np.ndarray | None = ...,
    execution_lag_bars: int = ...,
    initial_weights_risky: np.ndarray | None = ...,
    initial_cash_weight: float | None = ...,
    return_terminal_holdings: Literal[True],
) -> tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]: ...


def simulate_daily_mtm_backtest(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_test: np.ndarray,
    *,
    test_start_idx: int,
    rebalance_every: int,
    cost_bps: float,
    risk_free_annual: float,
    rf_daily: np.ndarray | None = None,
    execution_lag_bars: int = 0,
    initial_weights_risky: np.ndarray | None = None,
    initial_cash_weight: float | None = None,
    return_terminal_holdings: bool = False,
) -> tuple[np.ndarray, list[PortfolioStepOutput]] | tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]:
    """Propagate daily mark-to-market drifted weights and deduct transaction costs on rebalance days."""
    net_returns, step_outputs, term_risky, term_cash = _simulate_daily_mtm_with_terminal(
        decisions,
        daily_ret_test,
        test_start_idx=test_start_idx,
        rebalance_every=rebalance_every,
        cost_bps=cost_bps,
        risk_free_annual=risk_free_annual,
        rf_daily=rf_daily,
        execution_lag_bars=execution_lag_bars,
        initial_weights_risky=initial_weights_risky,
        initial_cash_weight=initial_cash_weight,
    )
    if return_terminal_holdings:
        return net_returns, step_outputs, term_risky, term_cash
    return net_returns, step_outputs


def _summarize_backtest_path(
    *,
    strategy_name: str,
    cal_level: str,
    cost_bps: float,
    rebalance_every: int,
    mean_mode: str,
    net_returns: np.ndarray,
    step_outputs: Sequence[PortfolioStepOutput],
    risk_free_annual: float,
    ew_excess_ret: np.ndarray,
    lw_minvar_excess_ret: np.ndarray,
    bootstrap_block_len: int,
    bootstrap_reps: int,
    seed: int,
    rf_daily: np.ndarray | None = None,
    lw_minvar_capped_excess_ret: np.ndarray | None = None,
    n_alpha_saturations: int = 0,
    min_alpha_t: float = 0.0,
    max_alpha_t: float = 0.0,
    mean_proj_radius: float = 0.0,
    mean_joint_radius: float = 0.0,
    paired_lw_pvalues: Mapping[str, float] | None = None,
    rw_stepdown_pvalues: Mapping[str, float] | None = None,
    dsr: float | None = None,
    mintrl: float | None = None,
) -> Stage2BacktestSummary:
    """Compute all mandatory ``Stage2BacktestSummary`` economic, risk, coverage, and p-value metrics."""
    r_net = np.asarray(net_returns, dtype=np.float64)
    n_days = int(r_net.size)
    n_reb = len(step_outputs)
    rf_vec = _resolve_rf_daily_vec(n_days, risk_free_annual, rf_daily)
    excess = r_net - rf_vec

    if n_days > 0:
        one_plus = np.maximum(1.0 + r_net, 1e-8)
        log_wealth = float(np.sum(np.log(one_plus)))
        ann_log = float(np.clip(log_wealth * (_TRADING_DAYS_PER_YEAR / float(n_days)), -20.0, 20.0))
        net_annual_return = float(np.expm1(ann_log))

        wealth = np.cumprod(one_plus)
        running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
        drawdowns = np.clip(1.0 - wealth / np.maximum(running_peak, 1e-12), 0.0, 1.0)
        max_drawdown = float(np.max(drawdowns))

        losses = -r_net
        var_5pct = float(np.quantile(losses, 0.95))
        tail_losses = losses[losses >= var_5pct - 1e-15]
        cvar_5pct = float(np.mean(tail_losses)) if tail_losses.size > 0 else var_5pct
    else:
        net_annual_return = 0.0
        max_drawdown = 0.0
        var_5pct = 0.0
        cvar_5pct = 0.0

    if n_days >= 2:
        vol_daily = float(np.std(r_net, ddof=1))
        net_annual_vol = float(_SQRT_252 * vol_daily) if math.isfinite(vol_daily) else 0.0
        ex_std = float(np.std(excess, ddof=1))
        ex_mean = float(np.mean(excess))
        net_sharpe = float(_SQRT_252 * ex_mean / ex_std) if (math.isfinite(ex_std) and ex_std > 1e-12) else 0.0

        downside = np.minimum(excess, 0.0)
        down_dev = math.sqrt(float(np.mean(downside * downside)))
        if down_dev > 1e-12:
            sortino = float(np.clip(_SQRT_252 * ex_mean / down_dev, -100.0, 100.0))
        else:
            sortino = net_sharpe
    else:
        net_annual_vol = 0.0
        net_sharpe = 0.0
        sortino = 0.0

    calmar = float(net_annual_return / max(max_drawdown, 1e-8)) if max_drawdown > 0.0 else 0.0

    if n_reb > 0:
        avg_to = float(np.mean([s.one_way_turnover for s in step_outputs]))
        avg_neff = float(np.mean([s.n_eff for s in step_outputs]))
        avg_lev = float(np.mean([s.leverage_c for s in step_outputs]))
        avg_rad = float(np.mean([s.radius for s in step_outputs]))
        avg_ms = float(np.mean([s.solver_ms for s in step_outputs]))

        cov_j_vals = [1.0 if s.covered_joint else 0.0 for s in step_outputs if s.covered_joint is not None]
        cov_pb_vals = [
            1.0 if s.covered_portfolio_bound else 0.0
            for s in step_outputs
            if s.covered_portfolio_bound is not None
        ]
        joint_cov = float(np.mean(cov_j_vals)) if cov_j_vals else 0.0
        port_bound_cov = float(np.mean(cov_pb_vals)) if cov_pb_vals else 0.0
        alphas = [float(s.alpha_t) for s in step_outputs]
        resolved_min_alpha = float(min(alphas)) if min_alpha_t == 0.0 else float(min_alpha_t)
        resolved_max_alpha = float(max(alphas)) if max_alpha_t == 0.0 else float(max_alpha_t)
        resolved_mean_proj = avg_rad if mean_proj_radius == 0.0 else float(mean_proj_radius)
    else:
        avg_to = 0.0
        avg_neff = 0.0
        avg_lev = 0.0
        avg_rad = 0.0
        avg_ms = 0.0
        joint_cov = 0.0
        port_bound_cov = 0.0
        resolved_min_alpha = float(min_alpha_t)
        resolved_max_alpha = float(max_alpha_t)
        resolved_mean_proj = float(mean_proj_radius)

    _, pval_ew = ledoit_wolf_sharpe_bootstrap_pvalue(
        excess,
        ew_excess_ret,
        block_len=bootstrap_block_len,
        n_boot=bootstrap_reps,
        seed=seed,
    )
    _, pval_lw = ledoit_wolf_sharpe_bootstrap_pvalue(
        excess,
        lw_minvar_excess_ret,
        block_len=bootstrap_block_len,
        n_boot=bootstrap_reps,
        seed=seed + 17,
    )
    if lw_minvar_capped_excess_ret is not None:
        _, pval_lw_capped = ledoit_wolf_sharpe_bootstrap_pvalue(
            excess,
            lw_minvar_capped_excess_ret,
            block_len=bootstrap_block_len,
            n_boot=bootstrap_reps,
            seed=seed + 31,
        )
    else:
        pval_lw_capped = 1.0

    return Stage2BacktestSummary(
        strategy_name=strategy_name,
        cal_level=cal_level,
        cost_bps=float(cost_bps),
        rebalance_every=int(rebalance_every),
        mean_mode=mean_mode,
        net_annual_return=net_annual_return,
        net_annual_vol=net_annual_vol,
        net_sharpe=net_sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        var_5pct=var_5pct,
        cvar_5pct=cvar_5pct,
        avg_one_way_turnover=avg_to,
        avg_n_eff=avg_neff,
        avg_leverage_c=avg_lev,
        joint_coverage=joint_cov,
        portfolio_bound_coverage=port_bound_cov,
        avg_radius=avg_rad,
        avg_solver_ms=avg_ms,
        lw_pval_vs_ew=pval_ew,
        lw_pval_vs_lw_minvar=pval_lw,
        n_days=n_days,
        n_rebalances=n_reb,
        lw_pval_vs_lw_minvar_capped=pval_lw_capped,
        n_alpha_saturations=int(n_alpha_saturations),
        min_alpha_t=resolved_min_alpha,
        max_alpha_t=resolved_max_alpha,
        mean_proj_radius=resolved_mean_proj,
        mean_joint_radius=float(mean_joint_radius),
        paired_lw_pvalues={str(k): float(v) for k, v in (paired_lw_pvalues or {}).items()},
        rw_stepdown_pvalues={str(k): float(v) for k, v in (rw_stepdown_pvalues or {}).items()},
        dsr=dsr,
        mintrl=mintrl,
    )


def _drifted_prev_simplex(
    w_prev_simplex: np.ndarray | None,
    daily_ret_all: np.ndarray,
    start_t: int,
    end_t: int,
    active_t: np.ndarray,
) -> np.ndarray | None:
    """Propagate previous simplex weights through realized daily asset returns ``[start_t, end_t)`` onto ``Delta_N``."""
    if w_prev_simplex is None:
        return None
    w = w_prev_simplex.copy()
    for d in range(start_t, end_t):
        r_d = daily_ret_all[d]
        gross = float(np.dot(w, r_d))
        denom = max(1.0 + gross, 1e-8)
        w = w * (1.0 + r_d) / denom
    act_sum = float(np.sum(w[active_t]))
    if act_sum > 1e-8 and np.all(np.isfinite(w)):
        out = np.zeros_like(w)
        out[active_t] = project_simplex(w[active_t] / act_sum)
        return out
    return w_prev_simplex


def _project_prev_simplex_to_active(
    w_prev_simplex: np.ndarray | None,
    active_t: np.ndarray,
) -> np.ndarray | None:
    """Project previous-fold terminal simplex weights onto ``active_t`` (returning ``None`` if zero active mass)."""
    if w_prev_simplex is None:
        return None
    arr = np.asarray(w_prev_simplex, dtype=np.float64)
    if arr.ndim != 1 or arr.shape != active_t.shape or not np.all(np.isfinite(arr)):
        return None
    w_pos = np.maximum(arr, 0.0)
    act_sum = float(np.sum(w_pos[active_t]))
    if act_sum <= 1e-8:
        return None
    out = np.zeros_like(w_pos, dtype=np.float64)
    out[active_t] = project_simplex(w_pos[active_t] / act_sum)
    return out


def _compute_terminal_simplex(
    decisions: Sequence[_RebalanceDecision],
    daily_ret_all: np.ndarray,
    t_total: int,
    *,
    fallback_prev: np.ndarray | None = None,
) -> np.ndarray | None:
    """Drift the last active rebalance simplex decision through realized returns to the end of the fold."""
    for dec in reversed(decisions):
        w = np.asarray(dec.weights_simplex, dtype=np.float64)
        if float(np.sum(w)) <= 1e-8 or not np.all(np.isfinite(w)):
            continue
        w_cur = w.copy()
        for d in range(int(dec.step_idx), int(t_total)):
            r_d = daily_ret_all[d]
            gross = float(np.dot(w_cur, r_d))
            denom = max(1.0 + gross, 1e-8)
            w_cur = np.maximum(w_cur * (1.0 + r_d) / denom, 0.0)
        tot = float(np.sum(w_cur))
        if tot > 1e-8 and np.all(np.isfinite(w_cur)):
            return np.ascontiguousarray(project_simplex(w_cur / tot), dtype=np.float64)
    return fallback_prev


def calibrate_causal_projected_1d(
    steps_slice: Sequence[ConformalSetStep],
    covs_slice: Sequence[WoodburyFactorCovariance],
    mu_slice: np.ndarray,
    y_fun_slice: np.ndarray,
    *,
    valid_mask_slice: np.ndarray,
    cfg: Stage2Config,
    eval_offset: int = 0,
    horizon_lag: int | None = None,
    rebalance_every: int | None = None,
    daily_ret_slice: np.ndarray | None = None,
    mode_override: SOCPMode | None = "socp",
    lambda_tc: float = 0.0,
    lambda_div: float = 0.0,
    tau_risk: float | None = None,
    initial_prev_simplex: np.ndarray | None = None,
    date_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, list[_RebalanceDecision]]:
    """Run strictly causal 1D projected portfolio conformal calibration and Test rebalance solves.

    Grounded in:
    - [models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5]
    - [models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]
    - [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6-7, 25]

    When ``date_idx`` is provided, matured 1D projected nonconformity scores are revealed strictly
    at ``date_idx[i] + horizon_lag <= date_idx[s]`` (recovering matured scores across purge/embargo gaps).
    Supports rebalance-aligned score pooling (``cfg.align_proj_rebalance_cadence``), delayed residue-class
    Radius-Space Conformal PID (``cfg.use_radius_pid``), and dual-radius decoupling for ``shrunk_mu``.
    """
    t_len = len(steps_slice)
    if len(covs_slice) != t_len:
        raise ValueError(f"steps_slice length {t_len} != covs_slice length {len(covs_slice)}")
    mu_arr = np.asarray(mu_slice, dtype=np.float64)
    y_arr = np.asarray(y_fun_slice, dtype=np.float64)
    vm_arr = np.asarray(valid_mask_slice, dtype=bool)
    if mu_arr.ndim != 2 or mu_arr.shape[0] != t_len or mu_arr.shape[1] == 0:
        raise ValueError(f"Expected 2D mu_slice of shape ({t_len}, N>0), got {mu_arr.shape}")
    n_assets = int(mu_arr.shape[1])
    if y_arr.shape != (t_len, n_assets) or vm_arr.shape != (t_len, n_assets):
        raise ValueError(
            f"Shape mismatch across mu_slice={mu_arr.shape}, y_fun_slice={y_arr.shape}, "
            f"valid_mask_slice={vm_arr.shape}"
        )

    date_arr: np.ndarray | None = None
    if date_idx is not None:
        date_arr = np.asarray(date_idx, dtype=np.int64)
        if date_arr.ndim != 1 or date_arr.shape[0] != t_len:
            raise ValueError(f"Expected 1D date_idx of shape ({t_len},), got {date_arr.shape}")
        if t_len > 1 and np.any(np.diff(date_arr) < 0):
            raise ValueError("date_idx must be non-decreasing")

    ret_arr: np.ndarray | None = None
    if daily_ret_slice is not None:
        ret_arr = np.asarray(daily_ret_slice, dtype=np.float64)
        if ret_arr.shape != (t_len, n_assets):
            raise ValueError(f"Expected daily_ret_slice shape {(t_len, n_assets)}, got {ret_arr.shape}")

    offset = int(eval_offset)
    if not (0 <= offset <= t_len):
        raise ValueError(f"eval_offset={eval_offset} out of range [0, {t_len}]")
    h_lag = int(cfg.horizon if horizon_lag is None else horizon_lag)
    if h_lag < 1:
        raise ValueError(f"horizon_lag must be >= 1, got {h_lag}")
    h_reb = int(cfg.rebalance_every if rebalance_every is None else rebalance_every)
    if h_reb < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {h_reb}")

    if t_len == 0:
        return np.empty(0, dtype=np.float64), []

    cal_level = steps_slice[0].cal_level
    resolved_mode: SOCPMode
    if mode_override is not None:
        resolved_mode = mode_override
    elif cal_level in ("Cal-1", "Cal-2") and steps_slice[0].box_lower is not None:
        resolved_mode = "box_lp"
    else:
        resolved_mode = "socp"

    decisions: list[_RebalanceDecision] = []
    w_prev_simplex: np.ndarray | None = None
    if initial_prev_simplex is not None:
        cand_prev = np.asarray(initial_prev_simplex, dtype=np.float64)
        if cand_prev.shape == (n_assets,) and np.all(np.isfinite(cand_prev)):
            w_prev_simplex = cand_prev.copy()
    prev_reb_s: int | None = None

    if cfg.radius_mode == "joint" or resolved_mode != "socp" or cal_level not in ("Cal-3", "Cal-4", "Cal-5"):
        r_joint = np.array([float(st.radius) for st in steps_slice], dtype=np.float64)
        for local_t in range(0, t_len - offset, h_reb):
            s = offset + local_t
            step = steps_slice[s]
            cov = covs_slice[s]
            active_s = vm_arr[s] & np.isfinite(mu_arr[s])
            if not np.any(active_s):
                decisions.append(
                    _RebalanceDecision(
                        step_idx=int(step.step_idx),
                        weights_simplex=np.zeros(n_assets, dtype=np.float64),
                        leverage_c=0.0,
                        radius=float(step.radius),
                        alpha_t=float(step.alpha_t),
                        expected_return=0.0,
                        ellipsoid_sigma=0.0,
                        worst_case_loss=0.0,
                        solver_ms=0.0,
                        covered_joint=None,
                        covered_portfolio_bound=None,
                        joint_radius=float(step.joint_radius),
                        alpha_saturated=bool(step.alpha_saturated),
                    )
                )
                continue

            w_prev_eff = (
                _drifted_prev_simplex(w_prev_simplex, ret_arr, prev_reb_s, s, active_s)
                if (prev_reb_s is not None and ret_arr is not None)
                else _project_prev_simplex_to_active(w_prev_simplex, active_s)
            )
            res = solve_calibration_portfolio_step(
                step,
                cov,
                mu_arr[s],
                active_mask_t=active_s,
                cfg=cfg,
                w_prev=w_prev_eff,
                mode_override=mode_override,
                lambda_tc=lambda_tc,
                lambda_div=lambda_div,
                tau_risk=tau_risk,
                init_w=w_prev_eff,
            )

            has_target = bool(np.any(active_s & np.isfinite(y_arr[s])))
            cov_j_joint: bool | None = None
            cov_pb_joint: bool | None = None
            if has_target:
                cov_j_joint, cov_pb_joint, _ = evaluate_calibration_step_coverage(
                    step,
                    cov,
                    mu_arr[s],
                    y_arr[s],
                    active_mask_t=active_s,
                    weights_simplex=res.weights_simplex,
                    eps_w=cfg.eps_w,
                )

            decisions.append(
                _RebalanceDecision(
                    step_idx=int(step.step_idx),
                    weights_simplex=res.weights_simplex,
                    leverage_c=res.leverage_c,
                    radius=float(step.radius),
                    alpha_t=float(step.alpha_t),
                    expected_return=res.expected_return,
                    ellipsoid_sigma=res.ellipsoid_sigma,
                    worst_case_loss=res.worst_case_loss,
                    solver_ms=res.solver_ms,
                    covered_joint=cov_j_joint,
                    covered_portfolio_bound=cov_pb_joint,
                    joint_radius=float(step.joint_radius),
                    alpha_saturated=bool(step.alpha_saturated),
                )
            )
            w_prev_simplex = res.weights_simplex
            prev_reb_s = s
        return r_joint, decisions

    z_proj_scores = np.full(t_len, np.nan, dtype=np.float64)
    z_proj_valid = np.zeros(t_len, dtype=bool)
    obs_valid_buf = np.zeros((t_len, n_assets), dtype=bool)
    is_factor_cov = np.zeros(t_len, dtype=bool)
    cov_sample_count = np.zeros(t_len, dtype=np.int64)
    r_proj_applied = np.full(t_len, np.nan, dtype=np.float64)
    is_rebalance_step = np.zeros(t_len, dtype=bool)
    past_w_opt: list[np.ndarray | None] = [None] * t_len

    min_req = max(2, int(cfg.min_cov_samples))
    burnin_req = max(int(cfg.min_score_burnin), min_req)
    alpha_init = float(np.clip(cfg.alpha, cfg.alpha_min, cfg.alpha_max))
    alpha_proj_curr = alpha_init
    use_pid = bool(cfg.use_radius_pid)
    pid_lr = float(cfg.radius_pid_lr)
    pid_u = np.zeros(h_lag, dtype=np.float64)
    align_cadence = bool(cfg.align_proj_rebalance_cadence)
    decouple_mu = bool(cfg.mean_mode == "shrunk_mu" and cfg.decouple_shrunk_mu_radius)
    entered_factor_regime = False
    w_warm_cur: np.ndarray | None = None
    w_last_test_reb: np.ndarray | None = w_prev_simplex.copy() if w_prev_simplex is not None else None
    next_reveal = 0

    for s in range(t_len):
        active_s = vm_arr[s] & np.isfinite(mu_arr[s])
        is_fac_s = bool(covs_slice[s].n_factors > 0 and np.any(covs_slice[s].b_std != 0.0))
        is_factor_cov[s] = is_fac_s
        if is_fac_s and not entered_factor_regime:
            entered_factor_regime = True
            alpha_proj_curr = alpha_init
            pid_u.fill(0.0)

        # 1. Reveal matured 1D projected scores strictly satisfying maturity (zero future lookahead).
        if date_arr is None:
            lag_single = s - h_lag
            reveal_indices = [lag_single] if lag_single >= 0 else []
        else:
            reveal_indices = []
            s_date = int(date_arr[s])
            while next_reveal < s and int(date_arr[next_reveal]) + h_lag <= s_date:
                reveal_indices.append(next_reveal)
                next_reveal += 1

        for lag in reveal_indices:
            w_lag = past_w_opt[lag]
            obs_lag = vm_arr[lag] & np.isfinite(y_arr[lag]) & np.isfinite(mu_arr[lag])
            obs_valid_buf[lag] = obs_lag
            if align_cadence and not bool(is_rebalance_step[lag]):
                continue
            if w_lag is not None and bool(np.any(obs_lag)) and float(np.sum(w_lag[obs_lag])) > 1e-8:
                w_eval = np.where(obs_lag, w_lag, 0.0)
                w_sum = float(np.sum(w_eval))
                if not math.isclose(w_sum, 1.0, rel_tol=0.0, abs_tol=1e-9):
                    w_eval = w_eval / w_sum
                mu_clean_lag = np.where(obs_lag, mu_arr[lag], 0.0)
                y_clean_lag = np.where(obs_lag, y_arr[lag], 0.0)
                denom_lag = math.sqrt(covs_slice[lag].quad_form(w_eval) + float(cfg.eps_w))
                z_lag = (float(np.dot(w_eval, mu_clean_lag)) - float(np.dot(w_eval, y_clean_lag))) / denom_lag
                z_proj_scores[lag] = z_lag
                z_proj_valid[lag] = True
                if math.isfinite(r_proj_applied[lag]) and (bool(is_factor_cov[lag]) or not is_fac_s):
                    err_lag = 1.0 if z_lag > r_proj_applied[lag] else 0.0
                    if use_pid:
                        r_cls = (int(date_arr[lag]) if date_arr is not None else lag) % h_lag
                        pid_u[r_cls] = float(
                            np.clip(pid_u[r_cls] + pid_lr * (err_lag - cfg.alpha), -5.0, 20.0)
                        )
                    elif cfg.aci_gamma > 0.0:
                        alpha_proj_curr = float(
                            np.clip(
                                alpha_proj_curr + cfg.aci_gamma * (cfg.alpha - err_lag),
                                cfg.alpha_min,
                                cfg.alpha_max,
                            )
                        )

        # 2. Calibrate step-s 1D projected conformal quantile / superquantile over causal_calibration_indices.
        step_s = steps_slice[s]
        base_alpha = alpha_init if use_pid else alpha_proj_curr
        if cal_level == "Cal-5":
            alpha_step = float(
                np.clip(
                    base_alpha * math.exp(-cfg.exo_aci_kappa * max(float(step_s.exo_shock_z), 0.0)),
                    cfg.alpha_min,
                    cfg.alpha_max,
                )
            )
        else:
            alpha_step = base_alpha

        alpha_sat_s = bool(
            (alpha_step <= float(cfg.alpha_min) + 1e-12) or (alpha_step >= float(cfg.alpha_max) - 1e-12)
        )

        cal_idx = causal_calibration_indices(s, h_lag, cfg.cal_window, min_idx=0, date_idx=date_arr)
        if cal_idx.size > 0 and bool(np.any(active_s)):
            v_act_s = obs_valid_buf[cal_idx][:, active_s]
            cov_sample_count[s] = int(np.sum(np.any(v_act_s, axis=1)))

        avail_idx = cal_idx[z_proj_valid[cal_idx]]
        if is_fac_s:
            fac_idx = avail_idx[is_factor_cov[avail_idx]]
            mature_idx = fac_idx[cov_sample_count[fac_idx] >= burnin_req]
            pool_idx = mature_idx if mature_idx.size >= min_req else fac_idx
        else:
            pool_idx = avail_idx

        if pool_idx.size > 0:
            pool_z = z_proj_scores[pool_idx]
            if cal_level == "Cal-3":
                r_raw = finite_sample_conformal_quantile(pool_z, alpha_step)
            else:
                r_raw = conformal_superquantile(pool_z, alpha_step)
        else:
            z_q = float(stats.norm.ppf(1.0 - alpha_step))
            if cal_level == "Cal-3":
                r_raw = z_q
            else:
                r_raw = float(stats.norm.pdf(z_q) / max(alpha_step, 1e-6))

        if use_pid:
            s_cls = (int(date_arr[s]) if date_arr is not None else s) % h_lag
            r_proj_s = max(float(r_raw) + float(pid_u[s_cls]), 0.0)
        else:
            r_proj_s = max(float(r_raw), 0.0)
        r_proj_applied[s] = r_proj_s
        step_applied = dataclasses.replace(
            step_s,
            radius=r_proj_s,
            alpha_t=alpha_step,
            n_cal_samples=int(pool_idx.size),
            alpha_saturated=alpha_sat_s,
        )

        # 3. Solve step-s optimal simplex weight w_s^* and build Test rebalance decisions.
        if s < offset:
            if not np.any(active_s):
                past_w_opt[s] = None
            else:
                need_warm_solve = (
                    w_warm_cur is None
                    or (s % h_reb == 0)
                    or not bool(np.all(active_s | (w_warm_cur == 0.0)))
                )
                if need_warm_solve:
                    w_warm_prev = _project_prev_simplex_to_active(w_warm_cur, active_s)
                    step_warm = (
                        dataclasses.replace(step_applied, radius=float(cfg.markowitz_risk_aversion))
                        if decouple_mu
                        else step_applied
                    )
                    res_warm = solve_calibration_portfolio_step(
                        step_warm,
                        covs_slice[s],
                        mu_arr[s],
                        active_mask_t=active_s,
                        cfg=cfg,
                        w_prev=w_warm_prev,
                        mode_override="socp",
                        lambda_tc=lambda_tc,
                        lambda_div=lambda_div,
                        tau_risk=None,
                        max_iter=min(cfg.solver_max_iter, 100),
                        init_w=w_warm_prev,
                    )
                    w_warm_cur = res_warm.weights_simplex
                    is_rebalance_step[s] = True
                    past_w_opt[s] = w_warm_cur
                elif not align_cadence:
                    past_w_opt[s] = w_warm_cur
        else:
            local_t = s - offset
            if local_t % h_reb == 0:
                if not np.any(active_s):
                    decisions.append(
                        _RebalanceDecision(
                            step_idx=int(step_applied.step_idx),
                            weights_simplex=np.zeros(n_assets, dtype=np.float64),
                            leverage_c=0.0,
                            radius=float(step_applied.radius),
                            alpha_t=float(step_applied.alpha_t),
                            expected_return=0.0,
                            ellipsoid_sigma=0.0,
                            worst_case_loss=0.0,
                            solver_ms=0.0,
                            covered_joint=None,
                            covered_portfolio_bound=None,
                            joint_radius=float(step_s.joint_radius),
                            alpha_saturated=alpha_sat_s,
                        )
                    )
                    past_w_opt[s] = None
                else:
                    w_prev_eff = (
                        _drifted_prev_simplex(w_prev_simplex, ret_arr, prev_reb_s, s, active_s)
                        if (prev_reb_s is not None and ret_arr is not None)
                        else _project_prev_simplex_to_active(w_prev_simplex, active_s)
                    )
                    if decouple_mu:
                        # Dual-radius decoupling: solve inner simplex weights with fixed risk-aversion scale
                        # decoupled from post-decision 1D scalar certificate r_proj_s.
                        step_inner = dataclasses.replace(step_applied, radius=float(cfg.markowitz_risk_aversion))
                        res = solve_calibration_portfolio_step(
                            step_inner,
                            covs_slice[s],
                            mu_arr[s],
                            active_mask_t=active_s,
                            cfg=cfg,
                            w_prev=w_prev_eff,
                            mode_override=mode_override,
                            lambda_tc=lambda_tc,
                            lambda_div=lambda_div,
                            tau_risk=None,
                            init_w=w_prev_eff,
                        )
                        lev_c, wc_loss = compute_leverage_dial(
                            float(res.expected_return),
                            float(res.ellipsoid_sigma),
                            float(r_proj_s),
                            tau_risk=float(tau_risk) if tau_risk is not None else None,
                            c_min=cfg.c_min,
                        )
                    else:
                        res = solve_calibration_portfolio_step(
                            step_applied,
                            covs_slice[s],
                            mu_arr[s],
                            active_mask_t=active_s,
                            cfg=cfg,
                            w_prev=w_prev_eff,
                            mode_override=mode_override,
                            lambda_tc=lambda_tc,
                            lambda_div=lambda_div,
                            tau_risk=tau_risk,
                            init_w=w_prev_eff,
                        )
                        wc_loss = float(res.worst_case_loss)
                        lev_c = float(res.leverage_c)

                    has_target = bool(np.any(active_s & np.isfinite(y_arr[s])))
                    cov_j: bool | None = None
                    cov_pb: bool | None = None
                    if has_target:
                        cov_j, cov_pb, _ = evaluate_calibration_step_coverage(
                            step_applied,
                            covs_slice[s],
                            mu_arr[s],
                            y_arr[s],
                            active_mask_t=active_s,
                            weights_simplex=res.weights_simplex,
                            eps_w=cfg.eps_w,
                        )

                    decisions.append(
                        _RebalanceDecision(
                            step_idx=int(step_applied.step_idx),
                            weights_simplex=res.weights_simplex,
                            leverage_c=lev_c,
                            radius=float(step_applied.radius),
                            alpha_t=float(step_applied.alpha_t),
                            expected_return=res.expected_return,
                            ellipsoid_sigma=res.ellipsoid_sigma,
                            worst_case_loss=wc_loss,
                            solver_ms=res.solver_ms,
                            covered_joint=cov_j,
                            covered_portfolio_bound=cov_pb,
                            joint_radius=float(step_s.joint_radius),
                            alpha_saturated=alpha_sat_s,
                        )
                    )
                    w_prev_simplex = res.weights_simplex
                    prev_reb_s = s
                    w_last_test_reb = res.weights_simplex
                    is_rebalance_step[s] = True
                    past_w_opt[s] = res.weights_simplex
            elif not align_cadence:
                past_w_opt[s] = _project_prev_simplex_to_active(w_last_test_reb, active_s)

    return r_proj_applied, decisions


def _build_stage2_rebalance_decisions(
    *,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
    mode_override: SOCPMode | None,
    lambda_tc: float,
    lambda_div: float,
    tau_risk: float | None,
    initial_prev_simplex: np.ndarray | None = None,
    steps_all: Sequence[ConformalSetStep] | None = None,
    covs_all: Sequence[WoodburyFactorCovariance] | None = None,
    horizon_lag: int | None = None,
    warmup_start_idx: int = 0,
    date_idx_all: np.ndarray | None = None,
) -> list[_RebalanceDecision]:
    """Solve Stage 2 rebalance weights across ``Test`` at cadence ``rebalance_every``."""
    t_test = len(steps_test)
    if t_test == 0:
        return []
    cal_level = steps_test[0].cal_level
    resolved_mode: SOCPMode = (
        mode_override
        if mode_override is not None
        else ("box_lp" if cal_level in ("Cal-1", "Cal-2") else "socp")
    )
    if cfg.radius_mode == "projected_1d" and resolved_mode == "socp" and cal_level in ("Cal-3", "Cal-4", "Cal-5"):
        if steps_all is not None and covs_all is not None:
            w_start = int(warmup_start_idx)
            date_slice = date_idx_all[w_start:] if date_idx_all is not None else None
            _, proj_decisions = calibrate_causal_projected_1d(
                steps_all,
                covs_all,
                mu_bar_all[w_start:],
                y_fun_all[w_start:],
                valid_mask_slice=valid_mask_all[w_start:],
                cfg=cfg,
                eval_offset=int(test_start_idx) - w_start,
                horizon_lag=horizon_lag,
                rebalance_every=rebalance_every,
                daily_ret_slice=daily_ret_all[w_start:],
                mode_override=mode_override,
                lambda_tc=lambda_tc,
                lambda_div=lambda_div,
                tau_risk=tau_risk,
                initial_prev_simplex=initial_prev_simplex,
                date_idx=date_slice,
            )
            return proj_decisions
        end_idx = int(test_start_idx) + t_test
        date_slice_te = date_idx_all[test_start_idx:end_idx] if date_idx_all is not None else None
        _, proj_decisions = calibrate_causal_projected_1d(
            steps_test,
            covs_test,
            mu_bar_all[test_start_idx:end_idx],
            y_fun_all[test_start_idx:end_idx],
            valid_mask_slice=valid_mask_all[test_start_idx:end_idx],
            cfg=cfg,
            eval_offset=0,
            horizon_lag=horizon_lag,
            rebalance_every=rebalance_every,
            daily_ret_slice=daily_ret_all[test_start_idx:end_idx],
            mode_override=mode_override,
            lambda_tc=lambda_tc,
            lambda_div=lambda_div,
            tau_risk=tau_risk,
            initial_prev_simplex=initial_prev_simplex,
            date_idx=date_slice_te,
        )
        return proj_decisions

    n_assets = mu_bar_all.shape[1]
    decisions: list[_RebalanceDecision] = []
    w_prev_simplex: np.ndarray | None = None
    if initial_prev_simplex is not None:
        cand_prev = np.asarray(initial_prev_simplex, dtype=np.float64)
        if cand_prev.shape == (n_assets,) and np.all(np.isfinite(cand_prev)):
            w_prev_simplex = cand_prev.copy()
    prev_reb_t: int | None = None

    for local_t in range(0, t_test, rebalance_every):
        global_t = test_start_idx + local_t
        step = steps_test[local_t]
        cov = covs_test[local_t]
        active_t = valid_mask_all[global_t] & np.isfinite(mu_bar_all[global_t])

        if not np.any(active_t):
            decisions.append(
                _RebalanceDecision(
                    step_idx=global_t,
                    weights_simplex=np.zeros(n_assets, dtype=np.float64),
                    leverage_c=0.0,
                    radius=float(step.radius),
                    alpha_t=float(step.alpha_t),
                    expected_return=0.0,
                    ellipsoid_sigma=0.0,
                    worst_case_loss=0.0,
                    solver_ms=0.0,
                    covered_joint=None,
                    covered_portfolio_bound=None,
                    joint_radius=float(step.joint_radius),
                    alpha_saturated=bool(step.alpha_saturated),
                )
            )
            continue

        w_prev_eff = (
            _drifted_prev_simplex(w_prev_simplex, daily_ret_all, prev_reb_t, global_t, active_t)
            if prev_reb_t is not None
            else _project_prev_simplex_to_active(w_prev_simplex, active_t)
        )
        res = solve_calibration_portfolio_step(
            step,
            cov,
            mu_bar_all[global_t],
            active_mask_t=active_t,
            cfg=cfg,
            w_prev=w_prev_eff,
            mode_override=mode_override,
            lambda_tc=lambda_tc,
            lambda_div=lambda_div,
            tau_risk=tau_risk,
            init_w=w_prev_eff,
        )

        has_target = bool(np.any(active_t & np.isfinite(y_fun_all[global_t])))
        cov_j: bool | None = None
        cov_pb: bool | None = None
        if has_target:
            cov_j, cov_pb, _ = evaluate_calibration_step_coverage(
                step,
                cov,
                mu_bar_all[global_t],
                y_fun_all[global_t],
                active_mask_t=active_t,
                weights_simplex=res.weights_simplex,
                eps_w=cfg.eps_w,
            )

        decisions.append(
            _RebalanceDecision(
                step_idx=global_t,
                weights_simplex=res.weights_simplex,
                leverage_c=res.leverage_c,
                radius=float(step.radius),
                alpha_t=float(step.alpha_t),
                expected_return=res.expected_return,
                ellipsoid_sigma=res.ellipsoid_sigma,
                worst_case_loss=res.worst_case_loss,
                solver_ms=res.solver_ms,
                covered_joint=cov_j,
                covered_portfolio_bound=cov_pb,
                joint_radius=float(step.joint_radius),
                alpha_saturated=bool(step.alpha_saturated),
            )
        )
        w_prev_simplex = res.weights_simplex
        prev_reb_t = global_t

    return decisions


def _compute_causal_gjr_garch_vol(
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Compute bundle-invariant causal GJR-GARCH(1,1) daily volatility ``[T_total, N]`` strictly from returns.

    Fits per-asset stationary GJR-GARCH(1,1) parameters ``(alpha_i, gamma_i, beta_i)`` with variance targeting
    ``omega_i = (1 - alpha_i - 0.5 * gamma_i - beta_i) * var_val2[i]`` strictly on ``Val-2``
    (``daily_ret_all[:test_start_idx]``) via vectorized Gaussian QMLE grid search, then filters strictly
    causally over ``t = 0 .. T_total - 1`` observing only ``r_{t-1} = daily_ret_all[t - 1]`` at step ``t >= 1``.
    """
    ret = np.asarray(daily_ret_all, dtype=np.float64)
    vm = np.asarray(valid_mask_all, dtype=bool)
    if ret.ndim != 2:
        raise ValueError(f"Expected 2D daily_ret_all [T, N], got shape={ret.shape}")
    t_total, n_assets = ret.shape
    if vm.shape != (t_total, n_assets):
        raise ValueError(f"Expected valid_mask_all shape {(t_total, n_assets)}, got {vm.shape}")
    t_split = int(test_start_idx)
    if not (0 <= t_split <= t_total):
        raise ValueError(f"test_start_idx={test_start_idx} out of bounds [0, {t_total}]")
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    floor_sq = floor * floor

    if t_total == 0 or n_assets == 0:
        return np.empty((t_total, n_assets), dtype=np.float64)

    r_val2 = ret[:t_split]
    vm_val2 = vm[:t_split]
    valid_v2 = vm_val2 & np.isfinite(r_val2)
    counts = np.sum(valid_v2, axis=0)  # [N]
    safe_cnt = np.maximum(counts, 1)
    r_v2_clean = np.where(valid_v2, r_val2, 0.0)
    mean_v2 = np.sum(r_v2_clean, axis=0) / safe_cnt
    centered_v2 = np.where(valid_v2, r_val2 - mean_v2[None, :], 0.0)
    ss_centered = np.sum(centered_v2 * centered_v2, axis=0)
    sum_sq_v2 = np.sum(r_v2_clean * r_v2_clean, axis=0)

    var_raw = np.where(
        counts >= 5,
        ss_centered / np.maximum(counts - 1, 1),
        np.where(counts >= 1, sum_sq_v2 / safe_cnt, floor_sq),
    )
    var_val2 = np.maximum(var_raw, floor_sq)  # [N]

    grid_params: list[tuple[float, float, float]] = [
        (a, g, b)
        for a in (0.03, 0.06, 0.10)
        for g in (0.0, 0.04, 0.08, 0.12)
        for b in (0.80, 0.85, 0.90)
        if (a + 0.5 * g + b) <= 0.985
    ]
    g_cnt = len(grid_params)
    alpha_g = np.array([p[0] for p in grid_params], dtype=np.float64)  # [G]
    gamma_g = np.array([p[1] for p in grid_params], dtype=np.float64)  # [G]
    beta_g = np.array([p[2] for p in grid_params], dtype=np.float64)  # [G]
    persist_g = alpha_g + 0.5 * gamma_g + beta_g
    omega_g = (1.0 - persist_g)[:, None] * var_val2[None, :]  # [G, N]

    h_g = np.broadcast_to(var_val2[None, :], (g_cnt, n_assets)).copy()  # [G, N]
    ll = np.zeros((g_cnt, n_assets), dtype=np.float64)

    for t in range(t_split):
        if t >= 1:
            v_prev = valid_v2[t - 1]
            if np.any(v_prev):
                r_prev = r_val2[t - 1, v_prev]
                neg_prev = (r_prev < 0.0).astype(np.float64)
                r_prev_sq = r_prev * r_prev
                h_upd = (
                    omega_g[:, v_prev]
                    + (alpha_g[:, None] + gamma_g[:, None] * neg_prev[None, :]) * r_prev_sq[None, :]
                    + beta_g[:, None] * h_g[:, v_prev]
                )
                h_g[:, v_prev] = np.maximum(h_upd, floor_sq)
        v_curr = valid_v2[t]
        if np.any(v_curr):
            r_curr_sq = r_val2[t, v_curr] * r_val2[t, v_curr]
            h_curr = h_g[:, v_curr]
            ll[:, v_curr] += -0.5 * (np.log(h_curr) + r_curr_sq[None, :] / h_curr)

    best_g = np.argmax(ll, axis=0)
    enough_obs = counts >= 15
    alpha_vec = np.where(enough_obs, alpha_g[best_g], 0.05)
    gamma_vec = np.where(enough_obs, gamma_g[best_g], 0.08)
    beta_vec = np.where(enough_obs, beta_g[best_g], 0.85)
    omega_vec = (1.0 - alpha_vec - 0.5 * gamma_vec - beta_vec) * var_val2

    h = np.empty((t_total, n_assets), dtype=np.float64)
    h_cur = var_val2.copy()
    h[0] = h_cur
    valid_all = vm & np.isfinite(ret)
    for t in range(1, t_total):
        v_prev_all = valid_all[t - 1]
        if np.any(v_prev_all):
            rp = ret[t - 1, v_prev_all]
            neg_p = (rp < 0.0).astype(np.float64)
            h_next = (
                omega_vec[v_prev_all]
                + (alpha_vec[v_prev_all] + gamma_vec[v_prev_all] * neg_p) * (rp * rp)
                + beta_vec[v_prev_all] * h_cur[v_prev_all]
            )
            h_cur[v_prev_all] = np.maximum(h_next, floor_sq)
        h[t] = h_cur

    return np.ascontiguousarray(np.maximum(np.sqrt(h), floor), dtype=np.float64)


def _compute_causal_ewma20_vol(
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    sigma_floor: float = 1e-4,
) -> np.ndarray:
    """Compute strictly causal 20-day EWMA daily volatility ``[T_total, N]`` (``span=20``, ``lam=19/21``)."""
    ret = np.asarray(daily_ret_all, dtype=np.float64)
    vm = np.asarray(valid_mask_all, dtype=bool)
    if ret.ndim != 2:
        raise ValueError(f"Expected 2D daily_ret_all [T, N], got shape={ret.shape}")
    t_total, n_assets = ret.shape
    if vm.shape != (t_total, n_assets):
        raise ValueError(f"Expected valid_mask_all shape {(t_total, n_assets)}, got {vm.shape}")
    floor = float(sigma_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"sigma_floor must be finite and > 0, got {sigma_floor}")
    floor_sq = floor * floor

    if t_total == 0 or n_assets == 0:
        return np.empty((t_total, n_assets), dtype=np.float64)

    lam = 19.0 / 21.0
    one_minus_lam = 2.0 / 21.0
    out = np.empty((t_total, n_assets), dtype=np.float64)
    var_state = np.full(n_assets, floor_sq, dtype=np.float64)
    initialized = np.zeros(n_assets, dtype=bool)
    out[0] = floor

    valid_all = vm & np.isfinite(ret)
    for t in range(1, t_total):
        v_prev = valid_all[t - 1]
        if np.any(v_prev):
            r_prev = ret[t - 1]
            r_prev_sq = r_prev * r_prev
            first = v_prev & (~initialized)
            upd = v_prev & initialized
            if np.any(first):
                var_state[first] = np.maximum(r_prev_sq[first], floor_sq)
                initialized[first] = True
            if np.any(upd):
                var_state[upd] = lam * var_state[upd] + one_minus_lam * r_prev_sq[upd]
        out[t] = np.maximum(np.sqrt(np.maximum(var_state, 0.0)), floor)

    return np.ascontiguousarray(out, dtype=np.float64)


def _build_classical_baseline_decisions(
    baseline_name: ClassicalBaselineName,
    *,
    daily_ret_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    t_test: int,
    rebalance_every: int,
    cfg: Stage2Config,
    gjr_sigma_all: np.ndarray | None = None,
    ewma20_sigma_all: np.ndarray | None = None,
    date_idx_all: np.ndarray | None = None,
) -> list[_RebalanceDecision]:
    """Solve causal classical portfolio baselines using ``causal_calibration_indices(t, 1, cfg.cal_window)``."""
    n_assets = daily_ret_all.shape[1]
    decisions: list[_RebalanceDecision] = []

    rp_sigma_panel: np.ndarray | None = None
    if baseline_name == "gjr_garch_risk_parity":
        rp_sigma_panel = (
            gjr_sigma_all
            if gjr_sigma_all is not None
            else _compute_causal_gjr_garch_vol(daily_ret_all, valid_mask_all, test_start_idx, cfg.sigma_floor)
        )
    elif baseline_name == "ewma20_risk_parity":
        rp_sigma_panel = (
            ewma20_sigma_all
            if ewma20_sigma_all is not None
            else _compute_causal_ewma20_vol(daily_ret_all, valid_mask_all, cfg.sigma_floor)
        )

    for local_t in range(0, t_test, rebalance_every):
        global_t = test_start_idx + local_t
        active_t = valid_mask_all[global_t]
        act_idx = np.flatnonzero(active_t)
        if act_idx.size == 0:
            decisions.append(
                _RebalanceDecision(
                    step_idx=global_t,
                    weights_simplex=np.zeros(n_assets, dtype=np.float64),
                    leverage_c=0.0,
                    radius=0.0,
                    alpha_t=float(cfg.alpha),
                    expected_return=0.0,
                    ellipsoid_sigma=0.0,
                    worst_case_loss=0.0,
                    solver_ms=0.0,
                    covered_joint=None,
                    covered_portfolio_bound=None,
                )
            )
            continue

        t0 = time.perf_counter()
        cal_idx = causal_calibration_indices(global_t, 1, cfg.cal_window, min_idx=0, date_idx=date_idx_all)
        if date_idx_all is not None:
            assert np.all(date_idx_all[cal_idx] + 1 <= date_idx_all[global_t])
        else:
            assert np.all(cal_idx + 1 <= global_t)
        m_act = int(act_idx.size)

        if baseline_name == "equal_weight_1_n" or m_act == 1:
            w_full = np.zeros(n_assets, dtype=np.float64)
            w_full[act_idx] = 1.0 / float(m_act)
        elif baseline_name in ("ledoit_wolf_min_var", "ledoit_wolf_min_var_capped"):
            cap_w = 1.0 if baseline_name == "ledoit_wolf_min_var" else float(cfg.w_max)
            r_win = daily_ret_all[np.ix_(cal_idx, act_idx)]
            if r_win.shape[0] < 3 or float(np.var(r_win)) <= 1e-16:
                w_full = np.zeros(n_assets, dtype=np.float64)
                w_full[act_idx] = 1.0 / float(m_act)
            else:
                lw = LedoitWolf(store_precision=False).fit(r_win)
                cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
                cov_full[np.ix_(act_idx, act_idx)] = np.asarray(lw.covariance_, dtype=np.float64)
                w_full = solve_min_variance_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol, w_max=cap_w)
        elif baseline_name in ("gjr_garch_risk_parity", "ewma20_risk_parity"):
            assert rp_sigma_panel is not None
            r_win = daily_ret_all[np.ix_(cal_idx, act_idx)]
            corr_act = np.eye(m_act, dtype=np.float64)
            if r_win.shape[0] >= 3:
                xc = r_win - np.mean(r_win, axis=0, keepdims=True)
                col_sd = np.std(xc, axis=0, ddof=1)
                good = col_sd > 1e-12
                if int(np.sum(good)) >= 2:
                    z = xc[:, good] / col_sd[None, good]
                    c_sub = (z.T @ z) / float(r_win.shape[0] - 1)
                    c_sub = np.clip(0.5 * (c_sub + c_sub.T), -1.0, 1.0)
                    np.fill_diagonal(c_sub, 1.0)
                    good_idx = np.flatnonzero(good)
                    corr_act[np.ix_(good_idx, good_idx)] = c_sub
            corr_shrunk = 0.90 * corr_act + 0.10 * np.eye(m_act, dtype=np.float64)
            sig_act = np.maximum(rp_sigma_panel[global_t, act_idx], cfg.sigma_floor)
            cov_act = (sig_act[:, None] * corr_shrunk) * sig_act[None, :]
            cov_full = np.eye(n_assets, dtype=np.float64) * (cfg.sigma_floor * cfg.sigma_floor)
            cov_full[np.ix_(act_idx, act_idx)] = cov_act
            w_full = solve_risk_parity_simplex(cov_full, active_mask=active_t, tol=cfg.solver_tol)
        elif baseline_name in ("hist_min_cvar", "hist_min_cvar_capped"):
            cap_w = 1.0 if baseline_name == "hist_min_cvar" else float(cfg.w_max)
            r_win_full = daily_ret_all[cal_idx]
            w_full = solve_historical_min_cvar_simplex(
                r_win_full,
                active_mask=active_t,
                alpha=0.05,
                l2_reg=1e-5,
                w_max=cap_w,
            )
        else:
            raise ValueError(f"Unknown classical baseline {baseline_name!r}")

        solver_ms = float((time.perf_counter() - t0) * 1000.0)
        decisions.append(
            _RebalanceDecision(
                step_idx=global_t,
                weights_simplex=w_full,
                leverage_c=1.0,
                radius=0.0,
                alpha_t=float(cfg.alpha),
                expected_return=0.0,
                ellipsoid_sigma=0.0,
                worst_case_loss=0.0,
                solver_ms=solver_ms,
                covered_joint=None,
                covered_portfolio_bound=None,
            )
        )

    return decisions


def _summarize_calibration_level_with_accum(
    *,
    cal_level: CalibrationLevel,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Summarize ``Cal-0..Cal-5`` under a uniform ``h_reb`` decision cadence and return raw fold accumulators."""
    t_test = len(steps_test)
    if t_test == 0:
        empty_summary = {
            "joint_coverage": 0.0,
            "portfolio_bound_coverage": 0.0,
            "ew_portfolio_bound_coverage": 0.0,
            "avg_radius": 0.0,
            "avg_joint_radius": 0.0,
            "radius_std": 0.0,
            "avg_realized_score": 0.0,
            "n_eval_days": 0.0,
        }
        empty_accum: dict[str, Any] = {
            "n_eval_days": 0,
            "n_steps": 0,
            "joint_cov_sum": 0.0,
            "opt_port_cov_sum": 0.0,
            "ew_port_cov_sum": 0.0,
            "realized_score_sum": 0.0,
            "radii": np.empty(0, dtype=np.float64),
            "joint_radii": np.empty(0, dtype=np.float64),
        }
        return empty_summary, empty_accum

    n_assets = mu_bar_all.shape[1]
    h_reb = max(1, int(rebalance_every))
    radii = np.array([float(s.radius) for s in steps_test], dtype=np.float64)
    joint_radii = np.array([float(s.joint_radius) for s in steps_test], dtype=np.float64)

    joint_cov_flags: list[float] = []
    opt_port_cov_flags: list[float] = []
    ew_port_cov_flags: list[float] = []
    realized_scores: list[float] = []
    w_opt_cur: np.ndarray | None = None

    for j in range(t_test):
        global_t = test_start_idx + j
        step = steps_test[j]
        cov = covs_test[j]
        active_t = valid_mask_all[global_t] & np.isfinite(mu_bar_all[global_t])
        if not np.any(active_t & np.isfinite(y_fun_all[global_t])):
            continue

        # Equal-weight bound check (fast O(NK)).
        cov_j, cov_ew, score_t = evaluate_calibration_step_coverage(
            step,
            cov,
            mu_bar_all[global_t],
            y_fun_all[global_t],
            active_mask_t=active_t,
            weights_simplex=None,
            eps_w=cfg.eps_w,
        )

        # Optimal uncertainty-set portfolio w*(x_t) updated on the exact same h_reb cadence across Cal-0..Cal-5.
        if w_opt_cur is None or (j % h_reb == 0) or not np.all(active_t | (w_opt_cur == 0.0)):
            if cal_level in ("Cal-1", "Cal-2") and step.box_lower is not None:
                act_idx = np.flatnonzero(active_t)
                best_k = int(act_idx[int(np.argmax(step.box_lower[act_idx]))])
                w_box = np.zeros(n_assets, dtype=np.float64)
                w_box[best_k] = 1.0
                w_opt_cur = w_box
            else:
                res_opt = solve_calibration_portfolio_step(
                    step,
                    cov,
                    mu_bar_all[global_t],
                    active_mask_t=active_t,
                    cfg=cfg,
                    lambda_tc=0.0,
                    lambda_div=cfg.lambda_div,
                    tau_risk=None,
                    max_iter=min(cfg.solver_max_iter, 40),
                    init_w=w_opt_cur if (w_opt_cur is not None and np.all(active_t | (w_opt_cur == 0.0))) else None,
                )
                w_opt_cur = res_opt.weights_simplex
        w_opt = w_opt_cur

        _, cov_opt, _ = evaluate_calibration_step_coverage(
            step,
            cov,
            mu_bar_all[global_t],
            y_fun_all[global_t],
            active_mask_t=active_t,
            weights_simplex=w_opt,
            eps_w=cfg.eps_w,
        )

        joint_cov_flags.append(1.0 if cov_j else 0.0)
        opt_port_cov_flags.append(1.0 if cov_opt else 0.0)
        ew_port_cov_flags.append(1.0 if cov_ew else 0.0)
        realized_scores.append(score_t)

    n_eval = len(joint_cov_flags)
    summary = {
        "joint_coverage": float(np.mean(joint_cov_flags)) if joint_cov_flags else 0.0,
        "portfolio_bound_coverage": float(np.mean(opt_port_cov_flags)) if opt_port_cov_flags else 0.0,
        "ew_portfolio_bound_coverage": float(np.mean(ew_port_cov_flags)) if ew_port_cov_flags else 0.0,
        "avg_radius": float(np.mean(radii)),
        "avg_joint_radius": float(np.mean(joint_radii)),
        "radius_std": float(np.std(radii, ddof=0)),
        "avg_realized_score": float(np.mean(realized_scores)) if realized_scores else 0.0,
        "n_eval_days": float(n_eval),
    }
    accum: dict[str, Any] = {
        "n_eval_days": int(n_eval),
        "n_steps": int(t_test),
        "joint_cov_sum": float(np.sum(joint_cov_flags)) if joint_cov_flags else 0.0,
        "opt_port_cov_sum": float(np.sum(opt_port_cov_flags)) if opt_port_cov_flags else 0.0,
        "ew_port_cov_sum": float(np.sum(ew_port_cov_flags)) if ew_port_cov_flags else 0.0,
        "realized_score_sum": float(np.sum(realized_scores)) if realized_scores else 0.0,
        "radii": radii,
        "joint_radii": joint_radii,
    }
    return summary, accum


def _summarize_calibration_level(
    *,
    cal_level: CalibrationLevel,
    steps_test: Sequence[ConformalSetStep],
    covs_test: Sequence[WoodburyFactorCovariance],
    mu_bar_all: np.ndarray,
    y_fun_all: np.ndarray,
    valid_mask_all: np.ndarray,
    test_start_idx: int,
    rebalance_every: int,
    cfg: Stage2Config,
) -> dict[str, float]:
    """Summarize ``Cal-0..Cal-5`` joint coverage, optimal ``w*(x_t)`` bound coverage, and radius statistics."""
    summary, _ = _summarize_calibration_level_with_accum(
        cal_level=cal_level,
        steps_test=steps_test,
        covs_test=covs_test,
        mu_bar_all=mu_bar_all,
        y_fun_all=y_fun_all,
        valid_mask_all=valid_mask_all,
        test_start_idx=test_start_idx,
        rebalance_every=rebalance_every,
        cfg=cfg,
    )
    return summary


def _stitch_optional_panel(
    val2_arr: np.ndarray | torch.Tensor | None,
    test_arr: np.ndarray | torch.Tensor | None,
    *,
    t_val2: int,
    t_test: int,
    name: str,
) -> np.ndarray | None:
    if val2_arr is None and test_arr is None:
        return None
    if val2_arr is None or test_arr is None:
        raise ValueError(f"Both val2_{name} and test_{name} must be provided together (or both None)")
    v2 = _as_float64(val2_arr)
    te = _as_float64(test_arr)
    if v2.shape[0] != t_val2 or te.shape[0] != t_test or v2.shape[1:] != te.shape[1:]:
        raise ValueError(f"Incompatible shapes for val2_{name}={v2.shape} and test_{name}={te.shape}")
    return np.ascontiguousarray(np.concatenate([v2, te], axis=0), dtype=np.float64)


def _extract_step1_sigma(
    stage1_sigma_h_all: np.ndarray,
    sigma_panel_all: np.ndarray | None,
    *,
    sigma_floor: float,
) -> np.ndarray:
    if sigma_panel_all is not None:
        raw = sigma_panel_all[:, :, 0] if sigma_panel_all.ndim == 3 else sigma_panel_all
    else:
        raw = stage1_sigma_h_all[:, :, 0]
    clean = np.where(np.isfinite(raw), np.maximum(raw, float(sigma_floor)), float(sigma_floor))
    return np.ascontiguousarray(clean, dtype=np.float64)


def _extract_initial_holdings(
    holdings_map: Mapping[Any, Any] | None,
    strategy_name: str,
    cost_bps: float,
    n_assets: int,
    *,
    holdings_by_ticker: Mapping[Any, Any] | None = None,
    tickers: Sequence[str] | None = None,
) -> tuple[np.ndarray | None, float | None]:
    if tickers is not None and holdings_by_ticker is not None:
        tk_key = (str(strategy_name), float(cost_bps))
        tk_entry = holdings_by_ticker.get(tk_key)
        if tk_entry is None:
            tk_entry = holdings_by_ticker.get(f"{strategy_name}::{float(cost_bps)}")
        if isinstance(tk_entry, Mapping) and isinstance(tk_entry.get("weights_risky"), Mapping):
            w_by_sym = {str(k).strip().upper(): v for k, v in tk_entry["weights_risky"].items()}
            total_in = 0.0
            for val_all in w_by_sym.values():
                if math.isfinite(float(val_all)):
                    total_in += float(val_all)
            w_vec = np.zeros(n_assets, dtype=np.float64)
            for idx, sym in enumerate(tickers):
                val = w_by_sym.get(str(sym).strip().upper(), 0.0)
                if math.isfinite(float(val)):
                    w_vec[idx] = float(val)
            dropped_weight = max(0.0, total_in - float(np.sum(w_vec)))
            c_raw = tk_entry.get("cash_weight")
            if c_raw is not None and math.isfinite(float(c_raw)):
                c_val: float | None = float(c_raw) + dropped_weight
            else:
                c_val = float(1.0 - float(np.sum(w_vec)))
            return np.ascontiguousarray(w_vec, dtype=np.float64), c_val

    if holdings_map is None:
        return None, None
    key = (str(strategy_name), float(cost_bps))
    entry = holdings_map.get(key)
    if entry is None:
        entry = holdings_map.get(f"{strategy_name}::{float(cost_bps)}")
    if entry is None:
        return None, None
    if isinstance(entry, Mapping):
        w_raw = entry.get("weights_risky")
        c_raw = entry.get("cash_weight")
    elif isinstance(entry, Sequence) and len(entry) == 2:
        w_raw, c_raw = entry[0], entry[1]
    else:
        return None, None
    if w_raw is None:
        return None, None
    w_arr = np.asarray(w_raw, dtype=np.float64)
    if w_arr.shape != (n_assets,) or not np.all(np.isfinite(w_arr)):
        return None, None
    c_val = float(c_raw) if (c_raw is not None and math.isfinite(float(c_raw))) else None
    return np.ascontiguousarray(w_arr, dtype=np.float64), c_val


def _extract_initial_prev_simplex(
    prev_simplex_map: Mapping[str, Any] | None,
    strategy_name: str,
    n_assets: int,
    *,
    prev_simplex_by_ticker: Mapping[str, Mapping[str, float]] | None = None,
    tickers: Sequence[str] | None = None,
) -> np.ndarray | None:
    if tickers is not None and prev_simplex_by_ticker is not None:
        sym_map = prev_simplex_by_ticker.get(str(strategy_name))
        if isinstance(sym_map, Mapping):
            w_vec = np.zeros(n_assets, dtype=np.float64)
            for idx, sym in enumerate(tickers):
                val = sym_map.get(str(sym).strip().upper(), 0.0)
                if math.isfinite(float(val)):
                    w_vec[idx] = max(float(val), 0.0)
            tot = float(np.sum(w_vec))
            if tot > 1e-8:
                return np.ascontiguousarray(w_vec / tot, dtype=np.float64)

    if prev_simplex_map is None:
        return None
    raw = prev_simplex_map.get(str(strategy_name))
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (n_assets,) or not np.all(np.isfinite(arr)):
        return None
    return np.ascontiguousarray(arr, dtype=np.float64)


def _apply_multiplicity_metrics(
    summaries: list[dict[str, Any]],
    excess_by_key: Mapping[tuple[str, float], np.ndarray],
    *,
    rf_daily_vec: np.ndarray,
    bootstrap_block_len: int,
    bootstrap_reps: int,
    seed: int,
    dsr_n_trials: int | None = None,
    dsr_n_trials_ref: int = DEFAULT_DSR_N_TRIALS_REF,
    sr_trials_std_ref_daily: float | None = None,
) -> dict[str, Any]:
    """Attach paired LW p-values, Romano-Wolf stepdown FWER p-values, and DSR/MinTRL per cost level."""
    by_cost: dict[float, list[int]] = {}
    for idx, rec in enumerate(summaries):
        c_bps = float(rec["cost_bps"])
        by_cost.setdefault(c_bps, []).append(idx)

    mt_report: dict[str, Any] = {}
    paired_specs: tuple[tuple[str, str, str], ...] = (
        ("Port-3_lora_cal4", "Port-3", "vs_Port-3"),
        ("Port-5", "Port-4", "vs_Port-4"),
        ("Port-4", "Port-3", "vs_Port-3"),
        ("Port-3", "Port-0", "vs_Port-0"),
    )
    key_rw_pair_specs: tuple[tuple[str, str, str], ...] = (
        ("Port-3_lora_cal4", "Port-3", "Port-3_lora_cal4_vs_Port-3"),
        ("Port-5", "Port-4", "Port-5_vs_Port-4"),
    )

    for c_bps, idxs in sorted(by_cost.items()):
        names_at_cost = {str(summaries[i]["strategy_name"]): i for i in idxs}
        cand_idxs = [i for i in idxs if _is_candidate_strategy(str(summaries[i]["strategy_name"]))]
        trial_idxs = cand_idxs if cand_idxs else idxs
        n_trials_scope = "port_candidates_only" if cand_idxs else "all_strategies"
        n_trials_intra = max(1, len(trial_idxs))
        n_trials = max(1, int(dsr_n_trials)) if dsr_n_trials is not None else n_trials_intra
        n_trials_matched = max(max(1, int(dsr_n_trials_ref)), n_trials_intra)
        n_trials_full = max(1, len(idxs))
        sr_daily_list: list[float] = []
        trial_series_list: list[np.ndarray] = []
        for i in trial_idxs:
            s_name = str(summaries[i]["strategy_name"])
            ex_vec = excess_by_key[(s_name, c_bps)]
            trial_series_list.append(ex_vec)
            if ex_vec.size >= 2:
                sd = float(np.std(ex_vec, ddof=1))
                if math.isfinite(sd) and sd > 1e-12:
                    sr_daily_list.append(float(np.mean(ex_vec)) / sd)
        sr_std_daily = float(np.std(sr_daily_list, ddof=1)) if len(sr_daily_list) >= 2 else None
        sr_std_for_ref = (
            float(sr_trials_std_ref_daily)
            if (sr_trials_std_ref_daily is not None and math.isfinite(sr_trials_std_ref_daily))
            else sr_std_daily
        )
        sr_std_ref_source = (
            "explicit_ref"
            if (sr_trials_std_ref_daily is not None and math.isfinite(sr_trials_std_ref_daily))
            else "intra_run"
        )
        corr_intra = _compute_trial_correlation_matrix(trial_series_list)
        n_eff_trials = min(max(compute_effective_n_trials(trial_series_list), 1.0), float(n_trials_intra))
        e_max_corr_intra = exact_corr_normal_max(corr_intra, n_mc=100_000, seed=42) if corr_intra is not None else 0.0

        # DSR & MinTRL per strategy: keep legacy `dsr` intact while emitting harmonized DSR fields.
        dsr_harmonized_map: dict[str, dict[str, float | None]] = {}
        for i in idxs:
            s_name = str(summaries[i]["strategy_name"])
            ex_vec = excess_by_key[(s_name, c_bps)]
            dsr_val, mintrl_val = compute_dsr_and_mintrl(
                ex_vec,
                n_trials=n_trials,
                sr_trials_std_daily=sr_std_daily,
                rf_daily=0.0,
            )
            dsr_intra_val, _ = compute_dsr_and_mintrl(
                ex_vec,
                n_trials=n_trials_intra,
                sr_trials_std_daily=sr_std_daily,
                rf_daily=0.0,
            )
            dsr_matched_val, _ = compute_dsr_and_mintrl(
                ex_vec,
                n_trials=n_trials_matched,
                sr_trials_std_daily=sr_std_for_ref,
                rf_daily=0.0,
            )
            dsr_neff_val, _ = compute_dsr_and_mintrl(
                ex_vec,
                n_trials=n_eff_trials,
                sr_trials_std_daily=sr_std_daily,
                rf_daily=0.0,
            )
            ex_fin = ex_vec[np.isfinite(ex_vec)]
            dsr_corr_f: float | None = None
            if ex_fin.size >= 4:
                ex_sd = float(np.std(ex_fin, ddof=1))
                if math.isfinite(ex_sd) and ex_sd > 1e-12:
                    sr_h = float(np.mean(ex_fin)) / ex_sd
                    sk_v = float(stats.skew(ex_fin, bias=False))
                    ku_v = float(stats.kurtosis(ex_fin, fisher=False, bias=False))
                    sk_v = sk_v if math.isfinite(sk_v) else 0.0
                    ku_v = ku_v if (math.isfinite(ku_v) and ku_v >= 1.0) else 3.0
                    vf = max(1.0 - sk_v * sr_h + 0.25 * (ku_v - 1.0) * (sr_h * sr_h), 1e-8)
                    sqrt_tm1 = math.sqrt(float(ex_fin.size - 1))
                    sr0_c = e_max_corr_intra / sqrt_tm1
                    val_c = float(stats.norm.cdf((sr_h - sr0_c) * sqrt_tm1 / math.sqrt(vf)))
                    dsr_corr_f = val_c if math.isfinite(val_c) else None
            dsr_f = None if dsr_val is None else float(dsr_val)
            dsr_intra_f = None if dsr_intra_val is None else float(dsr_intra_val)
            dsr_matched_f = None if dsr_matched_val is None else float(dsr_matched_val)
            dsr_neff_f = None if dsr_neff_val is None else float(dsr_neff_val)
            summaries[i]["dsr"] = dsr_f
            summaries[i]["dsr_intra_run_n_trials"] = dsr_intra_f
            summaries[i]["dsr_matched_n14"] = dsr_matched_f
            summaries[i]["dsr_n_eff"] = dsr_neff_f
            summaries[i]["dsr_corr_intra"] = dsr_corr_f
            summaries[i]["n_eff_trials"] = float(n_eff_trials)
            summaries[i]["mintrl"] = None if mintrl_val is None else float(mintrl_val)
            summaries[i]["paired_lw_pvalues"] = {}
            summaries[i]["rw_stepdown_pvalues"] = {}
            dsr_harmonized_map[s_name] = {
                "dsr": dsr_f,
                "dsr_intra_run_n_trials": dsr_intra_f,
                "dsr_matched_n14": dsr_matched_f,
                "dsr_n_eff": dsr_neff_f,
                "dsr_corr_intra": dsr_corr_f,
                "n_eff_trials": float(n_eff_trials),
            }

        # Paired studentized circular block-bootstrap LW tests.
        paired_out: dict[str, dict[str, float]] = {}
        for idx_p, (strat_a, strat_b, label) in enumerate(paired_specs):
            if strat_a in names_at_cost and strat_b in names_at_cost:
                ex_a = excess_by_key[(strat_a, c_bps)]
                ex_b = excess_by_key[(strat_b, c_bps)]
                d_sr, p_val = ledoit_wolf_sharpe_bootstrap_pvalue(
                    ex_a,
                    ex_b,
                    block_len=bootstrap_block_len,
                    n_boot=bootstrap_reps,
                    seed=seed + 101 + idx_p * 13,
                )
                summaries[names_at_cost[strat_a]]["paired_lw_pvalues"][label] = float(p_val)
                paired_out[f"{strat_a}_vs_{strat_b}"] = {"delta_sharpe": float(d_sr), "pvalue": float(p_val)}

        # Paired Romano-Wolf stepdown over key pairs (primary: one-sided greater; secondary: two-sided).
        key_pairs_payload: list[tuple[str, np.ndarray, np.ndarray]] = []
        key_pair_owner: dict[str, str] = {}
        for strat_a, strat_b, pair_lbl in key_rw_pair_specs:
            if strat_a in names_at_cost and strat_b in names_at_cost:
                key_pairs_payload.append((pair_lbl, excess_by_key[(strat_a, c_bps)], excess_by_key[(strat_b, c_bps)]))
                key_pair_owner[pair_lbl] = strat_a
        paired_rw_one_sided: dict[str, dict[str, float]] = {}
        paired_rw_two_sided: dict[str, dict[str, float]] = {}
        if key_pairs_payload:
            paired_rw_one_sided = romano_wolf_stepdown_pairs(
                key_pairs_payload,
                block_len=bootstrap_block_len,
                n_boot=bootstrap_reps,
                seed=seed + 411,
                alternative="greater",
            )
            paired_rw_two_sided = romano_wolf_stepdown_pairs(
                key_pairs_payload,
                block_len=bootstrap_block_len,
                n_boot=bootstrap_reps,
                seed=seed + 411,
                alternative="two-sided",
            )
            for pair_lbl, item in paired_rw_one_sided.items():
                owner = key_pair_owner[pair_lbl]
                summaries[names_at_cost[owner]]["rw_stepdown_pvalues"][f"paired_{pair_lbl}"] = float(item["p_rw"])
            for pair_lbl, item in paired_rw_two_sided.items():
                owner = key_pair_owner[pair_lbl]
                summaries[names_at_cost[owner]]["rw_stepdown_pvalues"][f"paired_{pair_lbl}_two_sided"] = float(
                    item["p_rw"]
                )

        # Romano-Wolf stepdown against EW and LW-MinVar-Capped.
        # Primary: one-sided (alternative="greater") candidate-only Port-* family.
        # Secondary diagnostic: two-sided full strategy family.
        rw_out: dict[str, dict[str, float]] = {}
        rw_out_two_sided_full: dict[str, dict[str, float]] = {}
        for ref_name, rw_key, s_off in (
            ("equal_weight_1_n", "vs_ew", 211),
            ("ledoit_wolf_min_var_capped", "vs_lw_minvar_capped", 311),
        ):
            if ref_name not in names_at_cost:
                continue
            ref_ex = excess_by_key[(ref_name, c_bps)]
            cands_port = {
                str(summaries[i]["strategy_name"]): excess_by_key[(str(summaries[i]["strategy_name"]), c_bps)]
                for i in trial_idxs
                if str(summaries[i]["strategy_name"]) != ref_name
            }
            cands_full = {
                str(summaries[i]["strategy_name"]): excess_by_key[(str(summaries[i]["strategy_name"]), c_bps)]
                for i in idxs
                if str(summaries[i]["strategy_name"]) != ref_name
            }
            if cands_port:
                p_rw_primary = romano_wolf_stepdown_pvalues(
                    cands_port,
                    ref_ex,
                    block_len=bootstrap_block_len,
                    n_boot=bootstrap_reps,
                    seed=seed + s_off,
                    alternative="greater",
                )
                for s_name, pv in p_rw_primary.items():
                    summaries[names_at_cost[s_name]]["rw_stepdown_pvalues"][rw_key] = float(pv)
                summaries[names_at_cost[ref_name]]["rw_stepdown_pvalues"][rw_key] = 1.0
                rw_out[rw_key] = {k: float(v) for k, v in p_rw_primary.items()}
            if cands_full:
                p_rw_full = romano_wolf_stepdown_pvalues(
                    cands_full,
                    ref_ex,
                    block_len=bootstrap_block_len,
                    n_boot=bootstrap_reps,
                    seed=seed + s_off,
                    alternative="two-sided",
                )
                for s_name, pv in p_rw_full.items():
                    summaries[names_at_cost[s_name]]["rw_stepdown_pvalues"][f"{rw_key}_two_sided_full"] = float(pv)
                summaries[names_at_cost[ref_name]]["rw_stepdown_pvalues"][f"{rw_key}_two_sided_full"] = 1.0
                rw_out_two_sided_full[rw_key] = {k: float(v) for k, v in p_rw_full.items()}

        mt_report[f"{c_bps:g}bps"] = {
            "n_trials": int(n_trials),
            "n_trials_intra_run": int(n_trials_intra),
            "n_trials_matched_n14": int(n_trials_matched),
            "n_eff_trials": float(n_eff_trials),
            "n_trials_full": int(n_trials_full),
            "n_trials_scope": n_trials_scope,
            "primary_rw_alternative": "greater",
            "primary_rw_family": n_trials_scope,
            "sr_trials_std_daily": None if sr_std_daily is None else float(sr_std_daily),
            "dsr_matched_n14_sr_std_source": sr_std_ref_source,
            "dsr_harmonized": dsr_harmonized_map,
            "n_days": int(rf_daily_vec.size),
            "paired_lw": paired_out,
            "paired_rw_stepdown": paired_rw_one_sided,
            "paired_rw_stepdown_two_sided": paired_rw_two_sided,
            "romano_wolf_stepdown": rw_out,
            "romano_wolf_stepdown_two_sided_full": rw_out_two_sided_full,
        }
    return mt_report


def _stitch_optional_panel_3way(
    val2_arr: np.ndarray | torch.Tensor | None,
    emb_arr: np.ndarray | torch.Tensor | None,
    test_arr: np.ndarray | torch.Tensor | None,
    *,
    t_val2: int,
    t_emb: int,
    t_test: int,
    name: str,
) -> np.ndarray | None:
    if val2_arr is None and test_arr is None:
        return None
    if val2_arr is None or test_arr is None:
        raise ValueError(f"Both val2_{name} and test_{name} must be provided together (or both None)")
    v2 = _as_float64(val2_arr)
    te = _as_float64(test_arr)
    if v2.shape[0] != t_val2 or te.shape[0] != t_test or v2.shape[1:] != te.shape[1:]:
        raise ValueError(f"Incompatible shapes for val2_{name}={v2.shape} and test_{name}={te.shape}")
    if t_emb <= 0:
        return np.ascontiguousarray(np.concatenate([v2, te], axis=0), dtype=np.float64)
    if emb_arr is not None:
        em = _as_float64(emb_arr)
        if em.shape[0] != t_emb or em.shape[1:] != v2.shape[1:]:
            raise ValueError(f"Incompatible shape for embargo_{name}={em.shape}; expected ({t_emb}, {v2.shape[1:]})")
    else:
        em = np.repeat(v2[-1:], t_emb, axis=0) if name == "sigma_panel" else np.zeros((t_emb, *v2.shape[1:]), dtype=np.float64)
    return np.ascontiguousarray(np.concatenate([v2, em, te], axis=0), dtype=np.float64)


def _compute_decision_telemetry(decs: Sequence[_RebalanceDecision]) -> dict[str, int | float]:
    if not decs:
        return {
            "n_alpha_saturations": 0,
            "min_alpha_t": 0.0,
            "max_alpha_t": 0.0,
            "mean_proj_radius": 0.0,
            "mean_joint_radius": 0.0,
        }
    alphas = [float(d.alpha_t) for d in decs]
    radii = [float(d.radius) for d in decs]
    j_radii = [float(d.joint_radius) for d in decs]
    return {
        "n_alpha_saturations": int(sum(1 for d in decs if bool(d.alpha_saturated))),
        "min_alpha_t": float(min(alphas)),
        "max_alpha_t": float(max(alphas)),
        "mean_proj_radius": float(np.mean(radii)),
        "mean_joint_radius": float(np.mean(j_radii)),
    }


def _resolve_date_idx_all(
    *,
    t_val2: int,
    t_emb: int,
    t_test: int,
    calendar_gap_bars: int,
    val2_date_idx: np.ndarray | None,
    embargo_date_idx: np.ndarray | None,
    test_date_idx: np.ndarray | None,
) -> np.ndarray | None:
    if val2_date_idx is not None and test_date_idx is not None:
        v2_d = np.asarray(val2_date_idx, dtype=np.int64)
        te_d = np.asarray(test_date_idx, dtype=np.int64)
        if v2_d.shape != (t_val2,) or te_d.shape != (t_test,):
            raise ValueError(f"date_idx shape mismatch: val2={v2_d.shape}, test={te_d.shape}")
        if t_emb > 0:
            if embargo_date_idx is not None:
                em_d = np.asarray(embargo_date_idx, dtype=np.int64)
                if em_d.shape != (t_emb,):
                    raise ValueError(f"embargo_date_idx shape {em_d.shape} != ({t_emb},)")
            else:
                em_d = np.arange(int(v2_d[-1]) + 1, int(v2_d[-1]) + 1 + t_emb, dtype=np.int64)
            out = np.ascontiguousarray(np.concatenate([v2_d, em_d, te_d], axis=0), dtype=np.int64)
        else:
            out = np.ascontiguousarray(np.concatenate([v2_d, te_d], axis=0), dtype=np.int64)
        if out.size > 1 and np.any(np.diff(out) < 0):
            raise ValueError("Combined date_idx must be non-decreasing")
        return out
    if val2_date_idx is not None or test_date_idx is not None:
        raise ValueError("Both val2_date_idx and test_date_idx must be provided together (or both None)")
    if int(calendar_gap_bars) > 0:
        gap = int(calendar_gap_bars)
        v2_d = np.arange(0, t_val2, dtype=np.int64)
        if t_emb > 0:
            em_d = np.arange(t_val2, t_val2 + t_emb, dtype=np.int64)
            te_d = np.arange(t_val2 + t_emb, t_val2 + t_emb + t_test, dtype=np.int64)
            return np.ascontiguousarray(np.concatenate([v2_d, em_d, te_d], axis=0), dtype=np.int64)
        te_d = np.arange(t_val2 + gap, t_val2 + gap + t_test, dtype=np.int64)
        return np.ascontiguousarray(np.concatenate([v2_d, te_d], axis=0), dtype=np.int64)
    if t_emb > 0:
        return np.arange(0, t_val2 + t_emb + t_test, dtype=np.int64)
    return None


def _extend_rf_daily_for_mtm(
    rf_daily: np.ndarray | None,
    *,
    t_test: int,
    n_mtm_days: int,
    risk_free_annual: float,
) -> np.ndarray:
    if rf_daily is None:
        return _resolve_rf_daily_vec(n_mtm_days, risk_free_annual, None)
    arr = np.asarray(rf_daily, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"rf_daily must be a finite 1D array, got shape {arr.shape}")
    if arr.size == n_mtm_days:
        return np.ascontiguousarray(arr, dtype=np.float64)
    if arr.size == t_test and n_mtm_days > t_test:
        pad = np.full(n_mtm_days - t_test, float(arr[-1]), dtype=np.float64)
        return np.ascontiguousarray(np.concatenate([arr, pad], axis=0), dtype=np.float64)
    raise ValueError(f"rf_daily length {arr.size} must match t_test={t_test} or n_mtm_days={n_mtm_days}")


def run_stage2_ablation_backtest(
    val2_out: Stage1Output,
    test_out: Stage1Output,
    *,
    val2_targets: np.ndarray | torch.Tensor,
    test_targets: np.ndarray | torch.Tensor,
    cfg: Stage2Config,
    quantiles: Sequence[float] = STAGE2_DEFAULT_QUANTILES,
    val2_sigma_panel: np.ndarray | torch.Tensor | None = None,
    test_sigma_panel: np.ndarray | torch.Tensor | None = None,
    val2_msg_vol: np.ndarray | torch.Tensor | None = None,
    test_msg_vol: np.ndarray | torch.Tensor | None = None,
    val2_msg_count: np.ndarray | torch.Tensor | None = None,
    test_msg_count: np.ndarray | torch.Tensor | None = None,
    test_target_valid_mask: np.ndarray | torch.Tensor | None = None,
    val2_h_repr: np.ndarray | torch.Tensor | None = None,
    test_h_repr: np.ndarray | torch.Tensor | None = None,
    val1_out: Stage1Output | None = None,
    val1_targets: np.ndarray | torch.Tensor | None = None,
    val1_valid_mask: np.ndarray | torch.Tensor | None = None,
    val1_sigma_panel: np.ndarray | torch.Tensor | None = None,
    val1_msg_vol: np.ndarray | torch.Tensor | None = None,
    val1_msg_count: np.ndarray | torch.Tensor | None = None,
    val1_h_repr: np.ndarray | torch.Tensor | None = None,
    val1_date_idx: np.ndarray | None = None,
    embargo_out: Stage1Output | None = None,
    embargo_targets: np.ndarray | torch.Tensor | None = None,
    embargo_valid_mask: np.ndarray | torch.Tensor | None = None,
    embargo_sigma_panel: np.ndarray | torch.Tensor | None = None,
    embargo_msg_vol: np.ndarray | torch.Tensor | None = None,
    embargo_msg_count: np.ndarray | torch.Tensor | None = None,
    embargo_h_repr: np.ndarray | torch.Tensor | None = None,
    embargo_date_idx: np.ndarray | None = None,
    val2_date_idx: np.ndarray | None = None,
    test_date_idx: np.ndarray | None = None,
    calendar_gap_bars: int = 0,
    include_trailing_mtm: bool = False,
    tickers: Sequence[str] | None = None,
    delisting_haircut_map: Mapping[str, float] | None = None,
    exit_taxonomy: Mapping[str, Any] | None = None,
    rf_daily: np.ndarray | None = None,
    cal_levels: Sequence[CalibrationLevel] = CALIBRATION_LEVELS,
    port_levels: Sequence[PortfolioLevel] = ("Port-0", "Port-1", "Port-2", "Port-3", "Port-4"),
    include_baselines: bool = True,
    include_box_portfolios: bool = False,
    initial_state: Mapping[str, Any] | None = None,
    return_daily_paths: bool = False,
) -> dict[str, Any]:
    """Run causal ``Cal-0..Cal-5`` calibration ladder, classical baselines, and ``Port-0..Port-5`` MTM backtests."""
    v2_q = _as_float64(val2_out.q_hat)
    te_q = _as_float64(test_out.q_hat)
    v2_sig_h = _as_float64(val2_out.sigma_h)
    te_sig_h = _as_float64(test_out.sigma_h)
    v2_y = _as_float64(val2_targets)
    te_y = _as_float64(test_targets)

    if v2_q.ndim != 4 or te_q.ndim != 4:
        raise ValueError(f"Expected 4D Stage1Output.q_hat [T, N, H, Q], got {v2_q.shape} and {te_q.shape}")
    t_val2, n_assets, h_len, q_len = v2_q.shape
    t_test = te_q.shape[0]
    if te_q.shape[1:] != (n_assets, h_len, q_len):
        raise ValueError(f"val2/test q_hat shape mismatch: {v2_q.shape} vs {te_q.shape}")
    if v2_sig_h.shape != (t_val2, n_assets, h_len) or te_sig_h.shape != (t_test, n_assets, h_len):
        raise ValueError(f"sigma_h shape mismatch: {v2_sig_h.shape} vs {te_sig_h.shape}")
    if v2_y.shape != (t_val2, n_assets, h_len) or te_y.shape != (t_test, n_assets, h_len):
        raise ValueError(f"targets shape mismatch: {v2_y.shape} vs {te_y.shape}")
    if t_val2 < 1 or t_test < 1:
        raise ValueError(f"Require non-empty Val-2 and Test splits, got T_val2={t_val2}, T_test={t_test}")

    tickers_norm: list[str] | None = None
    if tickers is not None:
        tickers_norm = [str(sym).strip().upper() for sym in tickers]
        if len(tickers_norm) != n_assets:
            raise ValueError(f"len(tickers)={len(tickers_norm)} does not match n_assets={n_assets}")

    v2_vm = _as_bool_mask(val2_out.valid_mask, (t_val2, n_assets))
    te_vm = _as_bool_mask(test_out.valid_mask, (t_test, n_assets))

    # Optional inference-only embargo block between Val-2 and Test (NEVER used for LoRA fitting).
    t_emb = 0
    if embargo_out is not None:
        if embargo_targets is None:
            raise ValueError("embargo_targets must be provided when embargo_out is provided")
        em_q = _as_float64(embargo_out.q_hat)
        em_sig_h = _as_float64(embargo_out.sigma_h)
        em_y = _as_float64(embargo_targets)
        if em_q.ndim != 4 or em_q.shape[1:] != (n_assets, h_len, q_len):
            raise ValueError(f"embargo q_hat shape mismatch: {em_q.shape} vs (*, {n_assets}, {h_len}, {q_len})")
        t_emb = int(em_q.shape[0])
        if em_sig_h.shape != (t_emb, n_assets, h_len) or em_y.shape != (t_emb, n_assets, h_len):
            raise ValueError(f"embargo sigma_h/targets shape mismatch for t_emb={t_emb}")
        em_vm = _as_bool_mask(
            embargo_valid_mask if embargo_valid_mask is not None else embargo_out.valid_mask,
            (t_emb, n_assets),
        )
        q_cat = np.concatenate([v2_q, em_q, te_q], axis=0)
        sig_h_cat = np.concatenate([v2_sig_h, em_sig_h, te_sig_h], axis=0)
        y_cat = np.concatenate([v2_y, em_y, te_y], axis=0)
        vm_cat = np.concatenate([v2_vm, em_vm, te_vm], axis=0)
    else:
        q_cat = np.concatenate([v2_q, te_q], axis=0)
        sig_h_cat = np.concatenate([v2_sig_h, te_sig_h], axis=0)
        y_cat = np.concatenate([v2_y, te_y], axis=0)
        vm_cat = np.concatenate([v2_vm, te_vm], axis=0)

    # Stitch [Val-2, (Embargo,) Test] chronologically so causal states warm up into Test.
    t_total = t_val2 + t_emb + t_test
    test_start_idx = t_val2 + t_emb
    stitched_out = Stage1Output(
        q_hat=torch.from_numpy(q_cat),
        sigma_h=torch.from_numpy(sig_h_cat),
        valid_mask=torch.from_numpy(vm_cat),
    )
    targets_all = np.ascontiguousarray(y_cat, dtype=np.float64)
    valid_mask_all = np.ascontiguousarray(vm_cat, dtype=bool)
    assert targets_all.shape == (t_total, n_assets, h_len)
    assert valid_mask_all.shape == (t_total, n_assets)

    date_idx_all = _resolve_date_idx_all(
        t_val2=t_val2,
        t_emb=t_emb,
        t_test=t_test,
        calendar_gap_bars=int(calendar_gap_bars),
        val2_date_idx=val2_date_idx,
        embargo_date_idx=embargo_date_idx,
        test_date_idx=test_date_idx,
    )

    sigma_panel_all = _stitch_optional_panel_3way(
        val2_sigma_panel, embargo_sigma_panel, test_sigma_panel,
        t_val2=t_val2, t_emb=t_emb, t_test=t_test, name="sigma_panel",
    )
    msg_vol_all = _stitch_optional_panel_3way(
        val2_msg_vol, embargo_msg_vol, test_msg_vol,
        t_val2=t_val2, t_emb=t_emb, t_test=t_test, name="msg_vol",
    )
    msg_count_all = _stitch_optional_panel_3way(
        val2_msg_count, embargo_msg_count, test_msg_count,
        t_val2=t_val2, t_emb=t_emb, t_test=t_test, name="msg_count",
    )
    h_repr_all = _stitch_optional_panel_3way(
        val2_h_repr, embargo_h_repr, test_h_repr,
        t_val2=t_val2, t_emb=t_emb, t_test=t_test, name="h_repr",
    )

    daily_ret_all = extract_daily_simple_returns(targets_all, valid_mask_all)
    daily_ret_test_base = daily_ret_all[test_start_idx:]
    assert daily_ret_test_base.shape == (t_test, n_assets)

    # Optional continuous year-end MTM using H - 1 trailing incremental daily returns from test_targets[-1].
    te_tvm_3d: np.ndarray | None = None
    if test_target_valid_mask is not None:
        tvm_raw = (
            test_target_valid_mask.detach().cpu().numpy()
            if isinstance(test_target_valid_mask, torch.Tensor)
            else np.asarray(test_target_valid_mask)
        )
        tvm_arr = np.asarray(tvm_raw, dtype=bool)
        if tvm_arr.ndim == 3 and tvm_arr.shape == (t_test, n_assets, h_len):
            te_tvm_3d = tvm_arr
            te_fin_1d = tvm_arr[:, :, 0] & np.isfinite(te_y[:, :, 0])
        elif tvm_arr.ndim == 2 and tvm_arr.shape == (t_test, n_assets):
            te_fin_1d = tvm_arr & np.isfinite(te_y[:, :, 0])
        else:
            raise ValueError(
                f"Expected test_target_valid_mask shape {(t_test, n_assets)} or {(t_test, n_assets, h_len)}, "
                f"got {tvm_arr.shape}"
            )
    else:
        te_fin_1d = te_vm & np.isfinite(te_y[:, :, 0])
    if include_trailing_mtm and h_len > 1:
        trailing_ret = extract_trailing_daily_simple_returns(te_y, valid_mask_last=te_vm[-1])
        trailing_vm = np.repeat(te_vm[-1:], trailing_ret.shape[0], axis=0)
        trailing_fin = np.isfinite(te_y[-1, :, 1:].T) & np.isfinite(te_y[-1, :, :-1].T)
        if te_tvm_3d is not None:
            trailing_fin = trailing_fin & te_tvm_3d[-1, :, 1:].T & te_tvm_3d[-1, :, :-1].T
        daily_ret_mtm_raw = np.ascontiguousarray(np.concatenate([daily_ret_test_base, trailing_ret], axis=0), dtype=np.float64)
        valid_mask_mtm = np.ascontiguousarray(np.concatenate([te_vm, trailing_vm], axis=0), dtype=bool)
        fin_mask_mtm = np.ascontiguousarray(np.concatenate([te_fin_1d, trailing_fin], axis=0), dtype=bool)
    else:
        trailing_ret = np.empty((0, n_assets), dtype=np.float64)
        daily_ret_mtm_raw = daily_ret_test_base
        valid_mask_mtm = te_vm
        fin_mask_mtm = te_fin_1d

    # Cause-specific exit taxonomy / delisting haircuts (applied strictly to MTM realized PnL).
    resolved_haircut_map: dict[str, float] = {}
    if exit_taxonomy is not None:
        resolved_haircut_map.update(resolve_delisting_haircut_map(exit_taxonomy, default_haircut=cfg.delisting_haircut))
    if delisting_haircut_map is not None:
        for raw_sym, raw_hc in delisting_haircut_map.items():
            resolved_haircut_map[str(raw_sym).strip().upper()] = float(raw_hc)

    daily_ret_test_mtm, delisting_events = apply_terminal_delisting_haircuts(
        daily_ret_mtm_raw,
        valid_mask_mtm,
        default_haircut=cfg.delisting_haircut,
        tickers=tickers_norm,
        delisting_haircut_map=resolved_haircut_map if resolved_haircut_map else None,
        targets_1d_finite=fin_mask_mtm,
    )
    n_mtm_days = int(daily_ret_test_mtm.shape[0])
    daily_ret_for_term = (
        np.ascontiguousarray(np.concatenate([daily_ret_all, trailing_ret], axis=0), dtype=np.float64)
        if trailing_ret.shape[0] > 0
        else daily_ret_all
    )
    t_total_for_term = int(daily_ret_for_term.shape[0])
    rf_daily_vec = _extend_rf_daily_for_mtm(
        rf_daily,
        t_test=t_test,
        n_mtm_days=n_mtm_days,
        risk_free_annual=cfg.risk_free_annual,
    )

    h_reb = int(cfg.rebalance_every)
    eff_h_single = min(h_reb, h_len)

    # 1. Trajectory Funnel inputs (beta = cfg.funnel_beta, full horizon H) for Cal-0..Cal-5 & Port-4..Port-5.
    w_fun_traj = compute_trajectory_funnel_weights(h_len, beta=cfg.funnel_beta)
    mu_traj, sig_traj, _ = extract_stage1_funnel_inputs(
        stitched_out,
        quantiles=quantiles,
        weights=w_fun_traj,
        mean_mode=cfg.mean_mode,
        mu_shrink_c=cfg.mu_shrink_c,
        risk_scale_source=cfg.risk_scale_source,
        alpha=cfg.alpha,
        sigma_panel=sigma_panel_all,
        sigma_floor=cfg.sigma_floor,
        scale_ewma_lambda=cfg.scale_ewma_lambda,
        use_ito_drift=cfg.use_ito_drift,
        downside_es_eta=cfg.downside_es_eta,
        downside_es_alpha=cfg.downside_es_alpha,
        scale_filter_mode=cfg.scale_filter_mode,
        jump_gate_lambda_max=cfg.jump_gate_lambda_max,
        jump_gate_lambda_min=cfg.jump_gate_lambda_min,
        jump_gate_kappa=cfg.jump_gate_kappa,
        jump_gate_delta0=cfg.jump_gate_delta0,
        jump_gate_news_boost=cfg.jump_gate_news_boost,
        msg_count=msg_count_all,
    )
    y_fun_traj = aggregate_targets_funnel(targets_all, w_fun_traj)

    # 2. Single-horizon h_reb inputs for Port-0..Port-3.
    w_fun_single = compute_trajectory_funnel_weights(h_len, beta=cfg.funnel_beta, single_step_idx=eff_h_single - 1)
    mu_single, sig_single, _ = extract_stage1_funnel_inputs(
        stitched_out,
        quantiles=quantiles,
        weights=w_fun_single,
        mean_mode=cfg.mean_mode,
        mu_shrink_c=cfg.mu_shrink_c,
        risk_scale_source=cfg.risk_scale_source,
        alpha=cfg.alpha,
        sigma_panel=sigma_panel_all,
        sigma_floor=cfg.sigma_floor,
        scale_ewma_lambda=cfg.scale_ewma_lambda,
        use_ito_drift=cfg.use_ito_drift,
        downside_es_eta=cfg.downside_es_eta,
        downside_es_alpha=cfg.downside_es_alpha,
        scale_filter_mode=cfg.scale_filter_mode,
        jump_gate_lambda_max=cfg.jump_gate_lambda_max,
        jump_gate_lambda_min=cfg.jump_gate_lambda_min,
        jump_gate_kappa=cfg.jump_gate_kappa,
        jump_gate_delta0=cfg.jump_gate_delta0,
        jump_gate_news_boost=cfg.jump_gate_news_boost,
        msg_count=msg_count_all,
    )
    y_fun_single = aggregate_targets_funnel(targets_all, w_fun_single)

    # 3. Evaluate Cal-0..Cal-5 calibration ladder on Test (caching steps & covs for Port-4 / optional box demos).
    resolved_port_levels: list[PortfolioLevel] = []
    for pl in port_levels:
        if pl not in PORTFOLIO_LEVELS:
            raise ValueError(f"Unknown portfolio level {pl!r}; expected one of {PORTFOLIO_LEVELS}")
        if pl not in resolved_port_levels:
            resolved_port_levels.append(pl)
    if cfg.enable_port5_lora and "Port-5" not in resolved_port_levels:
        resolved_port_levels.append("Port-5")

    traj_cal_cache: dict[CalibrationLevel, tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]]] = {}
    traj_cal_all_cache: dict[CalibrationLevel, tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]]] = {}
    calibration_summary: dict[str, dict[str, float]] = {}

    needed_traj_cals: list[CalibrationLevel] = []
    for cl in cal_levels:
        if cl not in CALIBRATION_LEVELS:
            raise ValueError(f"Unknown calibration level {cl!r}; expected one of {CALIBRATION_LEVELS}")
        if cl not in needed_traj_cals:
            needed_traj_cals.append(cl)
    if "Port-4" in resolved_port_levels and "Cal-5" not in needed_traj_cals:
        needed_traj_cals.append("Cal-5")
    if cfg.include_port4_decomp:
        for decomp_cl in ("Cal-4", "Cal-5"):
            typed_decomp_cl = cast(CalibrationLevel, decomp_cl)
            if typed_decomp_cl not in needed_traj_cals:
                needed_traj_cals.append(typed_decomp_cl)
    if include_box_portfolios:
        for box_cl in ("Cal-1", "Cal-2"):
            typed_box = cast(CalibrationLevel, box_cl)
            if typed_box not in needed_traj_cals:
                needed_traj_cals.append(typed_box)

    for cl in needed_traj_cals:
        if cl in ("Cal-3", "Cal-4", "Cal-5"):
            steps_all_cl, covs_all_cl = run_causal_calibration_ladder(
                mu_traj,
                sig_traj,
                y_fun_traj,
                valid_mask=valid_mask_all,
                cal_level=cl,
                cfg=cfg,
                eval_start_idx=0,
                horizon_lag=h_len,
                msg_vol=msg_vol_all,
                date_idx=date_idx_all,
            )
            traj_cal_all_cache[cl] = (steps_all_cl, covs_all_cl)
            traj_cal_cache[cl] = (steps_all_cl[test_start_idx:], covs_all_cl[test_start_idx:])
        else:
            steps_cl, covs_cl = run_causal_calibration_ladder(
                mu_traj,
                sig_traj,
                y_fun_traj,
                valid_mask=valid_mask_all,
                cal_level=cl,
                cfg=cfg,
                eval_start_idx=test_start_idx,
                horizon_lag=h_len,
                msg_vol=msg_vol_all,
                date_idx=date_idx_all,
            )
            traj_cal_cache[cl] = (steps_cl, covs_cl)

    calibration_accum: dict[str, dict[str, Any]] = {}
    for cl in cal_levels:
        steps_cl, covs_cl = traj_cal_cache[cl]
        cal_sum, cal_acc = _summarize_calibration_level_with_accum(
            cal_level=cl,
            steps_test=steps_cl,
            covs_test=covs_cl,
            mu_bar_all=mu_traj,
            y_fun_all=y_fun_traj,
            valid_mask_all=valid_mask_all,
            test_start_idx=test_start_idx,
            rebalance_every=h_reb,
            cfg=cfg,
        )
        calibration_summary[cl] = cal_sum
        calibration_accum[cl] = cal_acc

    prev_simplex_in: Mapping[str, Any] | None = None
    prev_simplex_by_ticker_in: Mapping[str, Mapping[str, float]] | None = None
    holdings_in: Mapping[Any, Any] | None = None
    holdings_by_ticker_in: Mapping[Any, Any] | None = None
    if initial_state is not None:
        raw_prev_tk = initial_state.get("prev_simplex_by_ticker")
        if isinstance(raw_prev_tk, Mapping):
            prev_simplex_by_ticker_in = raw_prev_tk
        raw_hold_tk = initial_state.get("holdings_by_ticker")
        if isinstance(raw_hold_tk, Mapping):
            holdings_by_ticker_in = raw_hold_tk
        state_n = initial_state.get("n_assets")
        if state_n is None or int(state_n) == n_assets:
            raw_prev = initial_state.get("prev_simplex")
            if isinstance(raw_prev, Mapping):
                prev_simplex_in = raw_prev
            raw_hold = initial_state.get("holdings")
            if isinstance(raw_hold, Mapping):
                holdings_in = raw_hold

    # 4. Build rebalance decision streams for classical baselines (EW & LW-MinVar uncapped/capped always built for LW p-values).
    ref_baselines: tuple[ClassicalBaselineName, ...] = (
        "equal_weight_1_n",
        "ledoit_wolf_min_var",
        "ledoit_wolf_min_var_capped",
    )
    baselines_to_solve: tuple[ClassicalBaselineName, ...] = (
        CLASSICAL_BASELINES if include_baselines else ref_baselines
    )
    gjr_sigma_all = (
        _compute_causal_gjr_garch_vol(daily_ret_all, valid_mask_all, test_start_idx, cfg.sigma_floor)
        if "gjr_garch_risk_parity" in baselines_to_solve
        else None
    )
    ewma20_sigma_all = (
        _compute_causal_ewma20_vol(daily_ret_all, valid_mask_all, cfg.sigma_floor)
        if "ewma20_risk_parity" in baselines_to_solve
        else None
    )
    baseline_decisions: dict[ClassicalBaselineName, list[_RebalanceDecision]] = {}
    for b_name in baselines_to_solve:
        baseline_decisions[b_name] = _build_classical_baseline_decisions(
            b_name,
            daily_ret_all=daily_ret_all,
            valid_mask_all=valid_mask_all,
            test_start_idx=test_start_idx,
            t_test=t_test,
            rebalance_every=h_reb,
            cfg=cfg,
            gjr_sigma_all=gjr_sigma_all,
            ewma20_sigma_all=ewma20_sigma_all,
            date_idx_all=date_idx_all,
        )

    # 5. Build rebalance decision streams for Port-0..Port-5 (+ optional Cal-1/Cal-2 box portfolios).
    strategy_specs: list[tuple[str, str, list[_RebalanceDecision]]] = []
    if include_baselines:
        for b_name in CLASSICAL_BASELINES:
            strategy_specs.append((b_name, "baseline", baseline_decisions[b_name]))

    if include_box_portfolios:
        for box_cl in ("Cal-1", "Cal-2"):
            typed_box = cast(CalibrationLevel, box_cl)
            b_steps, b_covs = traj_cal_cache[typed_box]
            strat_box = f"{box_cl}-Box"
            box_decs = _build_stage2_rebalance_decisions(
                steps_test=b_steps,
                covs_test=b_covs,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="box_lp",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=_extract_initial_prev_simplex(
                    prev_simplex_in, strat_box, n_assets,
                    prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
                ),
                date_idx_all=date_idx_all,
            )
            strategy_specs.append((strat_box, box_cl, box_decs))

    # Optional Val-1 bundle preparation for Fisher-consistent Val-1 LoRA fitting (S2-C2).
    val1_payload: dict[str, Any] | None = None
    if val1_out is not None and val1_targets is not None:
        v1_q = _as_float64(val1_out.q_hat)
        v1_sig_h = _as_float64(val1_out.sigma_h)
        v1_y = _as_float64(val1_targets)
        if v1_q.ndim != 4 or v1_q.shape[1:] != (n_assets, h_len, q_len):
            raise ValueError(f"val1 q_hat shape mismatch: {v1_q.shape} vs (*, {n_assets}, {h_len}, {q_len})")
        t_val1 = int(v1_q.shape[0])
        if v1_sig_h.shape != (t_val1, n_assets, h_len) or v1_y.shape != (t_val1, n_assets, h_len):
            raise ValueError(f"val1 sigma_h/targets shape mismatch for t_val1={t_val1}")
        v1_vm = _as_bool_mask(val1_valid_mask if val1_valid_mask is not None else val1_out.valid_mask, (t_val1, n_assets))
        v1_out_clean = Stage1Output(
            q_hat=torch.from_numpy(v1_q),
            sigma_h=torch.from_numpy(v1_sig_h),
            valid_mask=torch.from_numpy(v1_vm),
        )
        v1_sp = _as_float64(val1_sigma_panel) if val1_sigma_panel is not None else None
        v1_mv = _as_float64(val1_msg_vol) if val1_msg_vol is not None else None
        v1_mc = _as_float64(val1_msg_count) if val1_msg_count is not None else None
        v1_hr = _as_float64(val1_h_repr) if val1_h_repr is not None else None
        v1_d = np.asarray(val1_date_idx, dtype=np.int64) if val1_date_idx is not None else None
        val1_payload = {
            "out": v1_out_clean,
            "targets": v1_y,
            "valid_mask": v1_vm,
            "sigma_panel": v1_sp,
            "msg_vol": v1_mv,
            "msg_count": v1_mc,
            "h_repr": v1_hr,
            "date_idx": v1_d,
        }

    single_cal4_cache: tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]] | None = None
    lora_summary_dict: dict[str, Any] | None = None
    single_horizon_lora_summary: dict[str, Any] | None = None
    decomp_added = False

    def _append_port4_decomp() -> None:
        for decomp_name, decomp_cal in (
            ("Port-3b_funnel", cast(CalibrationLevel, "Cal-4")),
            ("Port-3c_funnel_cal5", cast(CalibrationLevel, "Cal-5")),
        ):
            s_dec, c_dec = traj_cal_cache[decomp_cal]
            s_dec_all, c_dec_all = traj_cal_all_cache[decomp_cal]
            decs_decomp = _build_stage2_rebalance_decisions(
                steps_test=s_dec,
                covs_test=c_dec,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=None,
                initial_prev_simplex=_extract_initial_prev_simplex(
                    prev_simplex_in, decomp_name, n_assets,
                    prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
                ),
                steps_all=s_dec_all,
                covs_all=c_dec_all,
                horizon_lag=h_len,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append((decomp_name, decomp_cal, decs_decomp))

    for pl in resolved_port_levels:
        if pl in ("Port-4", "Port-5") and cfg.include_port4_decomp and not decomp_added:
            _append_port4_decomp()
            decomp_added = True
        init_prev_pl = _extract_initial_prev_simplex(
            prev_simplex_in, pl, n_assets,
            prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
        )
        if pl == "Port-0":
            s_p0, c_p0 = run_causal_calibration_ladder(
                mu_single,
                sig_single,
                y_fun_single,
                valid_mask=valid_mask_all,
                cal_level="Cal-0",
                cfg=cfg,
                eval_start_idx=test_start_idx,
                horizon_lag=eff_h_single,
                msg_vol=msg_vol_all,
                date_idx=date_idx_all,
            )
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_p0,
                covs_test=c_p0,
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="markowitz",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append(("Port-0", "Cal-0", decs))

        elif pl == "Port-1":
            cfg_static = dataclasses.replace(cfg, aci_gamma=0.0)
            s_p1_all, c_p1_all = run_causal_calibration_ladder(
                mu_single,
                sig_single,
                y_fun_single,
                valid_mask=valid_mask_all,
                cal_level="Cal-3",
                cfg=cfg_static,
                eval_start_idx=0,
                horizon_lag=eff_h_single,
                msg_vol=msg_vol_all,
                date_idx=date_idx_all,
            )
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_p1_all[test_start_idx:],
                covs_test=c_p1_all[test_start_idx:],
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg_static,
                mode_override="socp",
                lambda_tc=0.0,
                lambda_div=0.0,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_p1_all,
                covs_all=c_p1_all,
                horizon_lag=eff_h_single,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append(("Port-1", "Cal-3", decs))

        elif pl in ("Port-2", "Port-3"):
            if single_cal4_cache is None:
                single_cal4_cache = run_causal_calibration_ladder(
                    mu_single,
                    sig_single,
                    y_fun_single,
                    valid_mask=valid_mask_all,
                    cal_level="Cal-4",
                    cfg=cfg,
                    eval_start_idx=0,
                    horizon_lag=eff_h_single,
                    msg_vol=msg_vol_all,
                    date_idx=date_idx_all,
                )
            s_c4_all, c_c4_all = single_cal4_cache
            lam_tc = cfg.lambda_tc if pl == "Port-3" else 0.0
            lam_div = cfg.lambda_div if pl == "Port-3" else 0.0
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_c4_all[test_start_idx:],
                covs_test=c_c4_all[test_start_idx:],
                mu_bar_all=mu_single,
                y_fun_all=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=lam_tc,
                lambda_div=lam_div,
                tau_risk=None,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_c4_all,
                covs_all=c_c4_all,
                horizon_lag=eff_h_single,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append((pl, "Cal-4", decs))
            if pl == "Port-3" and cfg.include_port4_decomp and not decomp_added:
                _append_port4_decomp()
                decomp_added = True

        elif pl == "Port-4":
            s_c5, c_c5 = traj_cal_cache["Cal-5"]
            s_c5_all, c_c5_all = traj_cal_all_cache["Cal-5"]
            eff_tau_risk = _resolve_effective_tau_risk(cfg)
            decs = _build_stage2_rebalance_decisions(
                steps_test=s_c5,
                covs_test=c_c5,
                mu_bar_all=mu_traj,
                y_fun_all=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=eff_tau_risk,
                initial_prev_simplex=init_prev_pl,
                steps_all=s_c5_all,
                covs_all=c_c5_all,
                horizon_lag=h_len,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append(("Port-4", "Cal-5", decs))

        elif pl == "Port-5" and not cfg.enable_lora_all_cals:
            decs_p5, lora_summary_dict = _run_port5_val2_lora_pipeline(
                stitched_out=stitched_out,
                mu_traj=mu_traj,
                sig_traj=sig_traj,
                y_fun_traj=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                h_repr_all=h_repr_all,
                w_fun_traj=w_fun_traj,
                quantiles=quantiles,
                t_val2=t_val2,
                test_start_idx=test_start_idx,
                h_len=h_len,
                h_reb=h_reb,
                cfg=cfg,
                initial_prev_simplex=init_prev_pl,
                date_idx_all=date_idx_all,
                val1_payload=val1_payload,
            )
            strategy_specs.append(("Port-5", "Cal-5", decs_p5))

    if cfg.include_port4_decomp and not decomp_added:
        _append_port4_decomp()
        decomp_added = True

    if cfg.enable_lora_all_cals:
        # 1) Single-horizon detached-radius LoRA adapter across Port-0..Port-3 family.
        mu_single_lora, sig_single_lora, warmup_single, single_summary = _fit_val2_lora_and_adapt_series(
            stitched_out=stitched_out,
            mu_series=mu_single,
            sig_series=sig_single,
            y_fun_series=y_fun_single,
            valid_mask_all=valid_mask_all,
            msg_vol_all=msg_vol_all,
            h_repr_all=h_repr_all,
            w_fun_series=w_fun_single,
            quantiles=quantiles,
            t_val2=t_val2,
            t_emb=t_emb,
            horizon_lag=eff_h_single,
            h_reb=h_reb,
            cfg=cfg,
            date_idx_all=date_idx_all,
            val1_payload=val1_payload,
        )
        cfg_static_lora = dataclasses.replace(cfg, aci_gamma=0.0)
        single_lora_cal_cache: dict[
            tuple[CalibrationLevel, float],
            tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
        ] = {}
        single_lora_specs: tuple[
            tuple[str, CalibrationLevel, Stage2Config, SOCPMode, float, float, float | None],
            ...,
        ] = (
            ("Port-0_lora", "Cal-0", cfg, "markowitz", 0.0, 0.0, None),
            ("Port-1_lora", "Cal-3", cfg_static_lora, "socp", 0.0, 0.0, None),
            ("Port-2_lora", "Cal-4", cfg, "socp", 0.0, 0.0, None),
            ("Port-3_lora_cal3", "Cal-3", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
            ("Port-3_lora_cal4", "Cal-4", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
            ("Port-3_lora_cal5", "Cal-5", cfg, "socp", cfg.lambda_tc, cfg.lambda_div, None),
        )
        for s_name, s_cal, s_cfg, s_mode, s_ltc, s_ldiv, s_tau in single_lora_specs:
            decs_single_lora = _evaluate_post_lora_portfolio_decisions(
                mu_post=mu_single_lora,
                sig_post=sig_single_lora,
                y_fun_series=y_fun_single,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                test_start_idx=test_start_idx,
                warmup_start=warmup_single,
                horizon_lag=eff_h_single,
                h_reb=h_reb,
                cal_level=s_cal,
                variant_cfg=s_cfg,
                mode_override=s_mode,
                lambda_tc=s_ltc,
                lambda_div=s_ldiv,
                tau_risk=s_tau,
                initial_prev_simplex=_extract_initial_prev_simplex(
                    prev_simplex_in, s_name, n_assets,
                    prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
                ),
                cal_cache=single_lora_cal_cache,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append((s_name, s_cal, decs_single_lora))

        # 2) Trajectory-funnel detached-radius LoRA adapter across Port-4/Port-5 family.
        mu_traj_lora, sig_traj_lora, warmup_traj, traj_summary = _fit_val2_lora_and_adapt_series(
            stitched_out=stitched_out,
            mu_series=mu_traj,
            sig_series=sig_traj,
            y_fun_series=y_fun_traj,
            valid_mask_all=valid_mask_all,
            msg_vol_all=msg_vol_all,
            h_repr_all=h_repr_all,
            w_fun_series=w_fun_traj,
            quantiles=quantiles,
            t_val2=t_val2,
            t_emb=t_emb,
            horizon_lag=h_len,
            h_reb=h_reb,
            cfg=cfg,
            date_idx_all=date_idx_all,
            val1_payload=val1_payload,
        )
        eff_tau_risk_lora = _resolve_effective_tau_risk(cfg)
        traj_lora_cal_cache: dict[
            tuple[CalibrationLevel, float],
            tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
        ] = {}
        traj_lora_specs: tuple[tuple[str, CalibrationLevel], ...] = (
            ("Port-4_lora_cal3", "Cal-3"),
            ("Port-4_lora_cal4", "Cal-4"),
            ("Port-5", "Cal-5"),
        )
        for t_name, t_cal in traj_lora_specs:
            decs_traj_lora = _evaluate_post_lora_portfolio_decisions(
                mu_post=mu_traj_lora,
                sig_post=sig_traj_lora,
                y_fun_series=y_fun_traj,
                valid_mask_all=valid_mask_all,
                daily_ret_all=daily_ret_all,
                msg_vol_all=msg_vol_all,
                test_start_idx=test_start_idx,
                warmup_start=warmup_traj,
                horizon_lag=h_len,
                h_reb=h_reb,
                cal_level=t_cal,
                variant_cfg=cfg,
                mode_override="socp",
                lambda_tc=cfg.lambda_tc,
                lambda_div=cfg.lambda_div,
                tau_risk=eff_tau_risk_lora,
                initial_prev_simplex=_extract_initial_prev_simplex(
                    prev_simplex_in, t_name, n_assets,
                    prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
                ),
                cal_cache=traj_lora_cal_cache,
                date_idx_all=date_idx_all,
            )
            strategy_specs.append((t_name, t_cal, decs_traj_lora))

        single_horizon_lora_summary = {
            **single_summary,
            "factor_active_steps": int(single_summary["n_factor_active_steps"]),
            "total_steps": int(single_summary["n_steps"]),
            "delta_w_frobenius": float(single_summary["delta_w_fro_norm"]),
        }
        lora_summary_dict = {
            **traj_summary,
            "single_horizon_lora_summary": dict(single_horizon_lora_summary),
        }

    # 6. Evaluate daily MTM paths and economic metrics across every cost_bps in cfg.cost_bps_grid.
    ew_excess_by_cost: dict[float, np.ndarray] = {}
    lw_excess_by_cost: dict[float, np.ndarray] = {}
    lw_capped_excess_by_cost: dict[float, np.ndarray] = {}
    ref_mtm_cache: dict[tuple[str, float], tuple[np.ndarray, list[PortfolioStepOutput], np.ndarray, float]] = {}
    terminal_holdings: dict[tuple[str, float], tuple[np.ndarray, float]] = {}
    terminal_holdings_by_ticker: dict[tuple[str, float], dict[str, Any]] = {}
    terminal_prev_simplex: dict[str, np.ndarray] = {}
    terminal_prev_simplex_by_ticker: dict[str, dict[str, float]] = {}
    alpha_curr_by_strategy: dict[str, float] = {}
    alpha_proj_curr_by_strategy: dict[str, float] = {}
    score_buffers_by_strategy: dict[str, dict[str, Any]] = {}

    for ref_b in ref_baselines:
        term_simp_ref = _compute_terminal_simplex(
            baseline_decisions[ref_b],
            daily_ret_for_term,
            t_total_for_term,
            fallback_prev=_extract_initial_prev_simplex(
                prev_simplex_in, ref_b, n_assets,
                prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
            ),
        )
        if term_simp_ref is not None:
            terminal_prev_simplex[ref_b] = term_simp_ref
            if tickers_norm is not None:
                terminal_prev_simplex_by_ticker[ref_b] = {
                    tickers_norm[k]: float(term_simp_ref[k]) for k in range(n_assets) if term_simp_ref[k] != 0.0
                }

    for cost_bps in cfg.cost_bps_grid:
        c_bps = float(cost_bps)
        for ref_name in ref_baselines:
            init_r, init_c = _extract_initial_holdings(
                holdings_in, ref_name, c_bps, n_assets,
                holdings_by_ticker=holdings_by_ticker_in, tickers=tickers_norm,
            )
            ret_ref, steps_ref, term_r, term_c = _simulate_daily_mtm_with_terminal(
                baseline_decisions[ref_name],
                daily_ret_test_mtm,
                test_start_idx=test_start_idx,
                rebalance_every=h_reb,
                cost_bps=c_bps,
                risk_free_annual=cfg.risk_free_annual,
                rf_daily=rf_daily_vec,
                execution_lag_bars=cfg.execution_lag_bars,
                initial_weights_risky=init_r,
                initial_cash_weight=init_c,
                delisting_events=delisting_events,
            )
            ref_mtm_cache[(ref_name, c_bps)] = (ret_ref, steps_ref, term_r, term_c)
            terminal_holdings[(ref_name, c_bps)] = (term_r, term_c)
            if tickers_norm is not None:
                terminal_holdings_by_ticker[(ref_name, c_bps)] = {
                    "weights_risky": {tickers_norm[k]: float(term_r[k]) for k in range(n_assets) if term_r[k] != 0.0},
                    "cash_weight": float(term_c),
                }

        ew_excess_by_cost[c_bps] = ref_mtm_cache[("equal_weight_1_n", c_bps)][0] - rf_daily_vec
        lw_excess_by_cost[c_bps] = ref_mtm_cache[("ledoit_wolf_min_var", c_bps)][0] - rf_daily_vec
        lw_capped_excess_by_cost[c_bps] = ref_mtm_cache[("ledoit_wolf_min_var_capped", c_bps)][0] - rf_daily_vec

    summaries_dicts: list[dict[str, Any]] = []
    excess_by_key: dict[tuple[str, float], np.ndarray] = {}
    daily_paths: dict[tuple[str, float], dict[str, Any]] = {}
    for strat_name, cal_lbl, decs in strategy_specs:
        tel = _compute_decision_telemetry(decs)
        if decs:
            alpha_curr_by_strategy[strat_name] = float(decs[-1].alpha_t)
            alpha_proj_curr_by_strategy[strat_name] = float(decs[-1].alpha_t)
            score_buffers_by_strategy[strat_name] = {
                "last_radius": float(decs[-1].radius),
                "last_joint_radius": float(decs[-1].joint_radius),
                "n_alpha_saturations": int(tel["n_alpha_saturations"]),
            }
        term_simp = _compute_terminal_simplex(
            decs,
            daily_ret_for_term,
            t_total_for_term,
            fallback_prev=_extract_initial_prev_simplex(
                prev_simplex_in, strat_name, n_assets,
                prev_simplex_by_ticker=prev_simplex_by_ticker_in, tickers=tickers_norm,
            ),
        )
        if term_simp is not None:
            terminal_prev_simplex[strat_name] = term_simp
            if tickers_norm is not None:
                terminal_prev_simplex_by_ticker[strat_name] = {
                    tickers_norm[k]: float(term_simp[k]) for k in range(n_assets) if term_simp[k] != 0.0
                }

        for cost_bps in cfg.cost_bps_grid:
            c_bps = float(cost_bps)
            cache_key = (strat_name, c_bps)
            if cache_key in ref_mtm_cache:
                net_ret, step_outs, term_r, term_c = ref_mtm_cache[cache_key]
            else:
                init_r, init_c = _extract_initial_holdings(
                    holdings_in, strat_name, c_bps, n_assets,
                    holdings_by_ticker=holdings_by_ticker_in, tickers=tickers_norm,
                )
                net_ret, step_outs, term_r, term_c = _simulate_daily_mtm_with_terminal(
                    decs,
                    daily_ret_test_mtm,
                    test_start_idx=test_start_idx,
                    rebalance_every=h_reb,
                    cost_bps=c_bps,
                    risk_free_annual=cfg.risk_free_annual,
                    rf_daily=rf_daily_vec,
                    execution_lag_bars=cfg.execution_lag_bars,
                    initial_weights_risky=init_r,
                    initial_cash_weight=init_c,
                    delisting_events=delisting_events,
                )
            terminal_holdings[cache_key] = (term_r, term_c)
            if tickers_norm is not None:
                terminal_holdings_by_ticker[cache_key] = {
                    "weights_risky": {tickers_norm[k]: float(term_r[k]) for k in range(n_assets) if term_r[k] != 0.0},
                    "cash_weight": float(term_c),
                }
            excess_by_key[cache_key] = net_ret - rf_daily_vec
            if return_daily_paths:
                daily_paths[cache_key] = {
                    "strategy_name": strat_name,
                    "cal_level": cal_lbl,
                    "cost_bps": c_bps,
                    "rebalance_every": int(h_reb),
                    "mean_mode": str(cfg.mean_mode),
                    "net_returns": net_ret,
                    "rf_daily": rf_daily_vec,
                    "step_outputs": step_outs,
                    "ew_excess_ret": ew_excess_by_cost[c_bps],
                    "lw_minvar_excess_ret": lw_excess_by_cost[c_bps],
                    "lw_minvar_capped_excess_ret": lw_capped_excess_by_cost[c_bps],
                    "telemetry": dict(tel),
                }
            summary_obj = _summarize_backtest_path(
                strategy_name=strat_name,
                cal_level=cal_lbl,
                cost_bps=c_bps,
                rebalance_every=h_reb,
                mean_mode=cfg.mean_mode,
                net_returns=net_ret,
                step_outputs=step_outs,
                risk_free_annual=cfg.risk_free_annual,
                rf_daily=rf_daily_vec,
                ew_excess_ret=ew_excess_by_cost[c_bps],
                lw_minvar_excess_ret=lw_excess_by_cost[c_bps],
                lw_minvar_capped_excess_ret=lw_capped_excess_by_cost[c_bps],
                bootstrap_block_len=cfg.bootstrap_block_len,
                bootstrap_reps=cfg.bootstrap_reps,
                seed=cfg.seed,
                n_alpha_saturations=int(tel["n_alpha_saturations"]),
                min_alpha_t=float(tel["min_alpha_t"]),
                max_alpha_t=float(tel["max_alpha_t"]),
                mean_proj_radius=float(tel["mean_proj_radius"]),
                mean_joint_radius=float(tel["mean_joint_radius"]),
            )
            summaries_dicts.append(summary_obj.to_dict())

    multiple_testing = _apply_multiplicity_metrics(
        summaries_dicts,
        excess_by_key,
        rf_daily_vec=rf_daily_vec,
        bootstrap_block_len=cfg.bootstrap_block_len,
        bootstrap_reps=cfg.bootstrap_reps,
        seed=cfg.seed,
    )

    out_payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "calibration_ladder": calibration_summary,
        "portfolios": summaries_dicts,
        "lora_summary": lora_summary_dict,
        "multiple_testing": multiple_testing,
        "n_trailing_mtm_days": int(trailing_ret.shape[0]),
        "n_embargo_bars": int(t_emb),
        "delisting_events": delisting_events,
    }
    if single_horizon_lora_summary is not None:
        out_payload["single_horizon_lora_summary"] = dict(single_horizon_lora_summary)
    if return_daily_paths:
        cov_filter_state: dict[str, Any] = {
            "last_step_idx": int(t_total - 1),
            "n_factors": int(cfg.n_factors),
            "ticker_sigma_last": (
                {tickers_norm[k]: float(sig_traj[-1, k]) for k in range(n_assets)}
                if tickers_norm is not None
                else None
            ),
        }
        out_payload["daily_paths"] = daily_paths
        out_payload["calibration_accum"] = calibration_accum
        out_payload["terminal_state"] = {
            "n_assets": int(n_assets),
            "tickers": list(tickers_norm) if tickers_norm is not None else None,
            "prev_simplex": terminal_prev_simplex,
            "holdings": terminal_holdings,
            "prev_simplex_by_ticker": terminal_prev_simplex_by_ticker if tickers_norm is not None else None,
            "holdings_by_ticker": terminal_holdings_by_ticker if tickers_norm is not None else None,
            "alpha_curr_by_strategy": alpha_curr_by_strategy,
            "alpha_proj_curr_by_strategy": alpha_proj_curr_by_strategy,
            "score_buffers_by_strategy": score_buffers_by_strategy,
            "cov_filter_state": cov_filter_state,
        }
    return out_payload


def _fit_val2_lora_and_adapt_series(
    *,
    stitched_out: Stage1Output,
    mu_series: np.ndarray,
    sig_series: np.ndarray,
    y_fun_series: np.ndarray,
    valid_mask_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    h_repr_all: np.ndarray | None,
    w_fun_series: np.ndarray,
    quantiles: Sequence[float],
    t_val2: int,
    horizon_lag: int,
    h_reb: int,
    cfg: Stage2Config,
    t_emb: int = 0,
    date_idx_all: np.ndarray | None = None,
    val1_payload: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, dict[str, Any]]:
    """Fit detached-radius LoRA strictly on ``Val-1`` (if requested & provided) or ``Val-2_lora`` and adapt tail."""
    use_val1 = bool(cfg.lora_fit_split == "val1" and val1_payload is not None)

    if h_repr_all is None:
        resolved_h_repr_tail = build_causal_forecast_h_repr(
            stitched_out,
            sig_series,
            funnel_weights=w_fun_series,
            quantiles=quantiles,
            alpha=cfg.alpha,
            sigma_floor=cfg.sigma_floor,
        )
    else:
        resolved_h_repr_tail = np.asarray(h_repr_all, dtype=np.float64)
        if resolved_h_repr_tail.ndim != 3 or resolved_h_repr_tail.shape[:2] != mu_series.shape:
            raise ValueError(
                f"Expected h_repr shape ({mu_series.shape[0]}, {mu_series.shape[1]}, d_in), got {resolved_h_repr_tail.shape}"
            )

    if use_val1:
        assert val1_payload is not None
        v1_out = cast(Stage1Output, val1_payload["out"])
        v1_targets = cast(np.ndarray, val1_payload["targets"])
        v1_vm = cast(np.ndarray, val1_payload["valid_mask"])
        v1_sp = cast(np.ndarray | None, val1_payload.get("sigma_panel"))
        v1_mv = cast(np.ndarray | None, val1_payload.get("msg_vol"))
        v1_mc = cast(np.ndarray | None, val1_payload.get("msg_count"))
        v1_hr_raw = cast(np.ndarray | None, val1_payload.get("h_repr"))
        v1_date = cast(np.ndarray | None, val1_payload.get("date_idx"))

        mu_fit, sig_fit, _ = extract_stage1_funnel_inputs(
            v1_out,
            quantiles=quantiles,
            weights=w_fun_series,
            mean_mode=cfg.mean_mode,
            mu_shrink_c=cfg.mu_shrink_c,
            risk_scale_source=cfg.risk_scale_source,
            alpha=cfg.alpha,
            sigma_panel=v1_sp,
            sigma_floor=cfg.sigma_floor,
            scale_ewma_lambda=cfg.scale_ewma_lambda,
            use_ito_drift=cfg.use_ito_drift,
            downside_es_eta=cfg.downside_es_eta,
            downside_es_alpha=cfg.downside_es_alpha,
            scale_filter_mode=cfg.scale_filter_mode,
            jump_gate_lambda_max=cfg.jump_gate_lambda_max,
            jump_gate_lambda_min=cfg.jump_gate_lambda_min,
            jump_gate_kappa=cfg.jump_gate_kappa,
            jump_gate_delta0=cfg.jump_gate_delta0,
            jump_gate_news_boost=cfg.jump_gate_news_boost,
            msg_count=v1_mc,
        )
        y_fit = aggregate_targets_funnel(v1_targets, w_fun_series)
        vm_fit = v1_vm
        msg_fit = v1_mv
        date_fit = v1_date
        if v1_hr_raw is not None:
            h_repr_fit = np.asarray(v1_hr_raw, dtype=np.float64)
        else:
            h_repr_fit = build_causal_forecast_h_repr(
                v1_out,
                sig_fit,
                funnel_weights=w_fun_series,
                quantiles=quantiles,
                alpha=cfg.alpha,
                sigma_floor=cfg.sigma_floor,
            )
        t_lora = int(mu_fit.shape[0])
        warmup_start = 0
        n_cal_warmup_bars = int(t_val2 + t_emb)
        fit_split_label = "val1"
    else:
        lora_idx, cal_warmup_idx = split_val2_lora_and_warmup(
            t_val2,
            lora_frac=cfg.lora_val2_frac,
            purge_bars=cfg.purge_bars,
            embargo_bars=cfg.embargo_bars,
        )
        t_lora = int(lora_idx.size)
        warmup_start = int(cal_warmup_idx[0])
        assert int(lora_idx[-1]) + cfg.purge_bars + cfg.embargo_bars < warmup_start
        mu_fit = mu_series[lora_idx]
        sig_fit = sig_series[lora_idx]
        y_fit = y_fun_series[lora_idx]
        vm_fit = valid_mask_all[lora_idx]
        msg_fit = msg_vol_all[lora_idx] if msg_vol_all is not None else None
        date_fit = date_idx_all[lora_idx] if date_idx_all is not None else None
        h_repr_fit = resolved_h_repr_tail[lora_idx]
        n_cal_warmup_bars = int(cal_warmup_idx.size) + int(t_emb)
        fit_split_label = "val2_fallback" if cfg.lora_fit_split == "val1" else "val2"

    # 1. Causal pre-LoRA calibration strictly within the fit split to obtain detached radii r_fixed.
    lora_stride = max(1, min(int(h_reb), 2))
    raw_lora_min_cov = min(int(cfg.min_cov_samples), max(12, 2 * int(cfg.n_factors)))
    eff_lora_min_cov = (
        raw_lora_min_cov
        if t_lora >= horizon_lag + raw_lora_min_cov
        else max(2, min(raw_lora_min_cov, max(2, t_lora - horizon_lag)))
    )
    cfg_lora = dataclasses.replace(
        cfg,
        min_cov_samples=eff_lora_min_cov,
        min_score_burnin=max(1, min(int(cfg.min_score_burnin), eff_lora_min_cov)),
    )

    lora_steps, lora_covs = run_causal_calibration_ladder(
        mu_fit,
        sig_fit,
        y_fit,
        valid_mask=vm_fit,
        cal_level="Cal-5",
        cfg=cfg_lora,
        eval_start_idx=0,
        horizon_lag=horizon_lag,
        msg_vol=msg_fit,
        date_idx=date_fit,
    )

    start_lora_step = min(t_lora - 1, horizon_lag + eff_lora_min_cov - 1) if t_lora > horizon_lag else 0
    step_indices = [t for t in range(start_lora_step, t_lora, lora_stride) if bool(np.any(vm_fit[t]))]
    if not step_indices:
        step_indices = [t for t in range(0, t_lora, h_reb) if bool(np.any(vm_fit[t]))]
    if not step_indices:
        fallback_valid = [t for t in range(t_lora) if bool(np.any(vm_fit[t]))]
        if not fallback_valid:
            raise ValueError("LoRA fit slice contains zero active assets across all bars")
        step_indices = [fallback_valid[0]]

    b_std_steps = [lora_covs[t].b_std for t in step_indices]
    psi_std_steps = [lora_covs[t].psi_std for t in step_indices]
    if cfg.radius_mode == "projected_1d":
        r_proj_lora, _ = calibrate_causal_projected_1d(
            lora_steps,
            lora_covs,
            mu_fit,
            y_fit,
            valid_mask_slice=vm_fit,
            cfg=cfg_lora,
            eval_offset=0,
            horizon_lag=horizon_lag,
            rebalance_every=h_reb,
            daily_ret_slice=None,
            mode_override="socp",
            lambda_tc=cfg.lambda_tc,
            lambda_div=cfg.lambda_div,
            tau_risk=None,
            date_idx=date_fit,
        )
        r_fixed_steps = [float(r_proj_lora[t]) for t in step_indices]
    else:
        r_fixed_steps = [float(lora_steps[t].radius) for t in step_indices]

    # 2. Fit Fisher-consistent detached-radius LoRA strictly on fit split.
    adapt_mu = bool(cfg.mean_mode == "shrunk_mu")
    adapter, fit_summary = fit_val2_detached_lora(
        h_repr_lora=h_repr_fit,
        mu_bar_lora=mu_fit,
        sigma_bar_lora=sig_fit,
        y_fun_lora=y_fit,
        b_std_steps=b_std_steps,
        psi_std_steps=psi_std_steps,
        r_fixed_steps=r_fixed_steps,
        step_indices=step_indices,
        valid_mask_lora=vm_fit,
        rank=cfg.lora_rank,
        alpha_lora=cfg.lora_alpha,
        trust_rho=cfg.lora_trust_rho,
        lr=cfg.lora_lr,
        epochs=cfg.lora_epochs,
        adapt_mu=adapt_mu,
        eps_w=cfg.eps_w,
        eps_tc=cfg.eps_tc,
        lambda_tc=cfg.lambda_tc,
        lambda_div=cfg.lambda_div,
        lambda_real=cfg.lora_lambda_real,
        w_max=cfg.w_max,
        seed=cfg.seed,
    )
    adapter.eval()

    # 3. Freeze adapter and adapt post-LoRA warmup + embargo + Test starting strictly at warmup_start.
    mu_post = mu_series.copy()
    sig_post = sig_series.copy()
    mu_adapted_tail, sig_adapted_tail = adapter.adapt_numpy(
        resolved_h_repr_tail[warmup_start:],
        mu_series[warmup_start:],
        sig_series[warmup_start:],
    )
    mu_post[warmup_start:] = mu_adapted_tail
    sig_post[warmup_start:] = np.maximum(sig_adapted_tail, cfg.sigma_floor)

    b_fro_norms = [float(np.linalg.norm(b, ord="fro")) for b in b_std_steps]
    summary_out: dict[str, Any] = {
        **fit_summary.to_dict(),
        "adapt_mu": adapt_mu,
        "lora_fit_split": fit_split_label,
        "lora_lambda_real": float(cfg.lora_lambda_real),
        "n_lora_bars": t_lora,
        "n_cal_warmup_bars": int(n_cal_warmup_bars),
        "cal_warmup_start_idx": warmup_start,
        "n_factor_active_steps": int(sum(1 for fn in b_fro_norms if fn > 1e-8)),
        "mean_b_std_fro_norm": float(np.mean(b_fro_norms)) if b_fro_norms else 0.0,
        "lora_min_cov_samples": int(eff_lora_min_cov),
    }
    return mu_post, sig_post, warmup_start, summary_out


def _evaluate_post_lora_portfolio_decisions(
    *,
    mu_post: np.ndarray,
    sig_post: np.ndarray,
    y_fun_series: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    test_start_idx: int,
    warmup_start: int,
    horizon_lag: int,
    h_reb: int,
    cal_level: CalibrationLevel,
    variant_cfg: Stage2Config,
    mode_override: SOCPMode | None,
    lambda_tc: float,
    lambda_div: float,
    tau_risk: float | None,
    initial_prev_simplex: np.ndarray | None = None,
    cal_cache: dict[
        tuple[CalibrationLevel, float],
        tuple[list[ConformalSetStep], list[WoodburyFactorCovariance]],
    ]
    | None = None,
    date_idx_all: np.ndarray | None = None,
) -> list[_RebalanceDecision]:
    """Run causal post-adaptation recalibration on ``[warmup_start:]`` and solve Test portfolio decisions."""
    eval_offset = int(test_start_idx) - int(warmup_start)
    date_tail = date_idx_all[warmup_start:] if date_idx_all is not None else None
    cache_key = (cal_level, float(variant_cfg.aci_gamma))
    if cal_cache is not None and cache_key in cal_cache:
        steps_all, covs_all = cal_cache[cache_key]
    else:
        msg_tail = msg_vol_all[warmup_start:] if msg_vol_all is not None else None
        steps_all_raw, covs_all = run_causal_calibration_ladder(
            mu_post[warmup_start:],
            sig_post[warmup_start:],
            y_fun_series[warmup_start:],
            valid_mask=valid_mask_all[warmup_start:],
            cal_level=cal_level,
            cfg=variant_cfg,
            eval_start_idx=(eval_offset if cal_level == "Cal-0" else 0),
            horizon_lag=horizon_lag,
            msg_vol=msg_tail,
            date_idx=date_tail,
        )
        # Shift step_idx from tail-relative indices back to global [Val-2, (Embargo,) Test] indices.
        steps_all = [
            dataclasses.replace(s, step_idx=int(s.step_idx) + warmup_start)
            for s in steps_all_raw
        ]
        if cal_cache is not None:
            cal_cache[cache_key] = (steps_all, covs_all)

    if cal_level == "Cal-0":
        steps_test = steps_all
        covs_test = covs_all
        steps_all_arg: Sequence[ConformalSetStep] | None = None
        covs_all_arg: Sequence[WoodburyFactorCovariance] | None = None
    else:
        steps_test = steps_all[eval_offset:]
        covs_test = covs_all[eval_offset:]
        steps_all_arg = steps_all
        covs_all_arg = covs_all

    return _build_stage2_rebalance_decisions(
        steps_test=steps_test,
        covs_test=covs_test,
        mu_bar_all=mu_post,
        y_fun_all=y_fun_series,
        valid_mask_all=valid_mask_all,
        daily_ret_all=daily_ret_all,
        test_start_idx=test_start_idx,
        rebalance_every=h_reb,
        cfg=variant_cfg,
        mode_override=mode_override,
        lambda_tc=lambda_tc,
        lambda_div=lambda_div,
        tau_risk=tau_risk,
        initial_prev_simplex=initial_prev_simplex,
        steps_all=steps_all_arg,
        covs_all=covs_all_arg,
        horizon_lag=horizon_lag,
        warmup_start_idx=warmup_start,
        date_idx_all=date_idx_all,
    )


def _run_port5_val2_lora_pipeline(
    *,
    stitched_out: Stage1Output,
    mu_traj: np.ndarray,
    sig_traj: np.ndarray,
    y_fun_traj: np.ndarray,
    valid_mask_all: np.ndarray,
    daily_ret_all: np.ndarray,
    msg_vol_all: np.ndarray | None,
    h_repr_all: np.ndarray | None,
    w_fun_traj: np.ndarray,
    quantiles: Sequence[float],
    t_val2: int,
    test_start_idx: int,
    h_len: int,
    h_reb: int,
    cfg: Stage2Config,
    initial_prev_simplex: np.ndarray | None = None,
    date_idx_all: np.ndarray | None = None,
    val1_payload: Mapping[str, Any] | None = None,
) -> tuple[list[_RebalanceDecision], dict[str, Any]]:
    """Fit detached-radius LoRA, recalibrate on post-LoRA warmup -> Test, and solve Port-5."""
    t_emb = int(test_start_idx) - int(t_val2)
    mu_post, sig_post, warmup_start, summary_out = _fit_val2_lora_and_adapt_series(
        stitched_out=stitched_out,
        mu_series=mu_traj,
        sig_series=sig_traj,
        y_fun_series=y_fun_traj,
        valid_mask_all=valid_mask_all,
        msg_vol_all=msg_vol_all,
        h_repr_all=h_repr_all,
        w_fun_series=w_fun_traj,
        quantiles=quantiles,
        t_val2=t_val2,
        t_emb=t_emb,
        horizon_lag=h_len,
        h_reb=h_reb,
        cfg=cfg,
        date_idx_all=date_idx_all,
        val1_payload=val1_payload,
    )
    decs_p5 = _evaluate_post_lora_portfolio_decisions(
        mu_post=mu_post,
        sig_post=sig_post,
        y_fun_series=y_fun_traj,
        valid_mask_all=valid_mask_all,
        daily_ret_all=daily_ret_all,
        msg_vol_all=msg_vol_all,
        test_start_idx=test_start_idx,
        warmup_start=warmup_start,
        horizon_lag=h_len,
        h_reb=h_reb,
        cal_level="Cal-5",
        variant_cfg=cfg,
        mode_override="socp",
        lambda_tc=cfg.lambda_tc,
        lambda_div=cfg.lambda_div,
        tau_risk=_resolve_effective_tau_risk(cfg),
        initial_prev_simplex=initial_prev_simplex,
        date_idx_all=date_idx_all,
    )
    return decs_p5, summary_out


def _copy_lora_summary_dict(src: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy a (possibly nested) LoRA diagnostic summary mapping into plain ``dict`` containers."""
    out: dict[str, Any] = {}
    for k, v in src.items():
        if isinstance(v, Mapping):
            out[str(k)] = _copy_lora_summary_dict(v)
        elif isinstance(v, list):
            out[str(k)] = list(v)
        else:
            out[str(k)] = v
    return out


def _aggregate_lora_summary_dicts(lora_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recursively aggregate flat and nested LoRA diagnostic summary mappings across folds."""
    agg: dict[str, Any] = {}
    sum_int_keys = {"n_lora_bars", "n_cal_warmup_bars"}
    for k, v0 in lora_dicts[0].items():
        key = str(k)
        if isinstance(v0, Mapping):
            nested_list = [
                cast(Mapping[str, Any], lr[k])
                for lr in lora_dicts
                if isinstance(lr.get(k), Mapping)
            ]
            if nested_list:
                agg[key] = _aggregate_lora_summary_dicts(nested_list)
        elif isinstance(v0, bool):
            agg[key] = bool(v0)
        elif isinstance(v0, str):
            agg[key] = str(v0)
        elif key in sum_int_keys:
            agg[key] = int(sum(int(lr[k]) for lr in lora_dicts if k in lr))
        elif isinstance(v0, int):
            agg[key] = round(float(np.mean([float(lr[k]) for lr in lora_dicts if k in lr])))
        else:
            agg[key] = float(np.mean([float(lr[k]) for lr in lora_dicts if k in lr]))
    return agg


def stitch_multifold_backtest_summaries(
    fold_results: Sequence[Mapping[str, Any]],
    *,
    cfg: Stage2Config,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], dict[str, Any] | None]:
    """Chronologically stitch multi-fold OOS daily return streams and recompute headline metrics & LW p-values."""
    if not fold_results:
        raise ValueError("fold_results must contain at least one fold result")

    if len(fold_results) == 1:
        single = fold_results[0]
        return (
            {str(k): dict(v) for k, v in single["calibration_ladder"].items()},
            [dict(p) for p in single["portfolios"]],
            _copy_lora_summary_dict(single["lora_summary"]) if single.get("lora_summary") is not None else None,
        )

    for idx, fr in enumerate(fold_results):
        if "daily_paths" not in fr:
            raise ValueError(
                f"fold_results[{idx}] is missing 'daily_paths'; call run_stage2_ablation_backtest(..., return_daily_paths=True)"
            )
        if not isinstance(fr["daily_paths"], Mapping):
            raise TypeError(f"fold_results[{idx}]['daily_paths'] must be a Mapping")

    r_f_daily = float((1.0 + float(cfg.risk_free_annual)) ** (1.0 / _TRADING_DAYS_PER_YEAR) - 1.0)
    first_paths = cast(Mapping[tuple[str, float], Mapping[str, Any]], fold_results[0]["daily_paths"])
    all_paths = [cast(Mapping[tuple[str, float], Mapping[str, Any]], fr["daily_paths"]) for fr in fold_results]

    stitched_portfolios: list[dict[str, Any]] = []
    stitched_excess_by_key: dict[tuple[str, float], np.ndarray] = {}
    stitched_rf_vec: np.ndarray | None = None
    for key, p0 in first_paths.items():
        strat_name, cost_bps = str(key[0]), float(key[1])
        matched = []
        for f_idx, pm in enumerate(all_paths):
            if key not in pm:
                raise KeyError(f"Strategy/cost key {key!r} missing from fold_results[{f_idx}]['daily_paths']")
            matched.append(pm[key])

        stitched_net_ret = np.ascontiguousarray(
            np.concatenate([np.asarray(fp["net_returns"], dtype=np.float64) for fp in matched], axis=0),
            dtype=np.float64,
        )
        stitched_steps: list[PortfolioStepOutput] = [
            step for fp in matched for step in cast(Sequence[PortfolioStepOutput], fp["step_outputs"])
        ]
        if all("rf_daily" in fp for fp in matched):
            rf_cat = np.ascontiguousarray(
                np.concatenate([np.asarray(fp["rf_daily"], dtype=np.float64) for fp in matched], axis=0),
                dtype=np.float64,
            )
        else:
            rf_cat = np.full(stitched_net_ret.shape[0], r_f_daily, dtype=np.float64)
        stitched_rf_vec = rf_cat
        stitched_excess_by_key[(strat_name, cost_bps)] = stitched_net_ret - rf_cat

        if all("ew_excess_ret" in fp for fp in matched):
            stitched_ew_excess = np.ascontiguousarray(
                np.concatenate([np.asarray(fp["ew_excess_ret"], dtype=np.float64) for fp in matched], axis=0),
                dtype=np.float64,
            )
        else:
            ew_key = ("equal_weight_1_n", cost_bps)
            if not all(ew_key in pm for pm in all_paths):
                raise ValueError(f"Missing equal_weight_1_n daily path for cost_bps={cost_bps}")
            stitched_ew_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(pm[ew_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                    axis=0,
                ),
                dtype=np.float64,
            )

        if all("lw_minvar_excess_ret" in fp for fp in matched):
            stitched_lw_excess = np.ascontiguousarray(
                np.concatenate([np.asarray(fp["lw_minvar_excess_ret"], dtype=np.float64) for fp in matched], axis=0),
                dtype=np.float64,
            )
        else:
            lw_key = ("ledoit_wolf_min_var", cost_bps)
            if not all(lw_key in pm for pm in all_paths):
                raise ValueError(f"Missing ledoit_wolf_min_var daily path for cost_bps={cost_bps}")
            stitched_lw_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(pm[lw_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                    axis=0,
                ),
                dtype=np.float64,
            )

        stitched_lw_capped_excess: np.ndarray | None = None
        if all("lw_minvar_capped_excess_ret" in fp for fp in matched):
            stitched_lw_capped_excess = np.ascontiguousarray(
                np.concatenate(
                    [np.asarray(fp["lw_minvar_capped_excess_ret"], dtype=np.float64) for fp in matched],
                    axis=0,
                ),
                dtype=np.float64,
            )
        else:
            lw_cap_key = ("ledoit_wolf_min_var_capped", cost_bps)
            if all(lw_cap_key in pm for pm in all_paths):
                stitched_lw_capped_excess = np.ascontiguousarray(
                    np.concatenate(
                        [np.asarray(pm[lw_cap_key]["net_returns"], dtype=np.float64) - r_f_daily for pm in all_paths],
                        axis=0,
                    ),
                    dtype=np.float64,
                )

        # Aggregate alpha saturation & dual-radius telemetry across stitched folds.
        n_sat_tot = 0
        min_alphas: list[float] = []
        max_alphas: list[float] = []
        proj_rads: list[float] = []
        joint_rads: list[float] = []
        for fp in matched:
            tel_fp = fp.get("telemetry")
            if isinstance(tel_fp, Mapping):
                n_sat_tot += int(tel_fp.get("n_alpha_saturations", 0))
                min_alphas.append(float(tel_fp.get("min_alpha_t", 0.0)))
                max_alphas.append(float(tel_fp.get("max_alpha_t", 0.0)))
                proj_rads.append(float(tel_fp.get("mean_proj_radius", 0.0)))
                joint_rads.append(float(tel_fp.get("mean_joint_radius", 0.0)))

        summary = _summarize_backtest_path(
            strategy_name=strat_name,
            cal_level=str(p0["cal_level"]),
            cost_bps=cost_bps,
            rebalance_every=int(p0["rebalance_every"]),
            mean_mode=str(p0["mean_mode"]),
            net_returns=stitched_net_ret,
            step_outputs=stitched_steps,
            risk_free_annual=cfg.risk_free_annual,
            rf_daily=rf_cat,
            ew_excess_ret=stitched_ew_excess,
            lw_minvar_excess_ret=stitched_lw_excess,
            lw_minvar_capped_excess_ret=stitched_lw_capped_excess,
            bootstrap_block_len=cfg.bootstrap_block_len,
            bootstrap_reps=cfg.bootstrap_reps,
            seed=cfg.seed,
            n_alpha_saturations=n_sat_tot,
            min_alpha_t=(min(min_alphas) if min_alphas else 0.0),
            max_alpha_t=(max(max_alphas) if max_alphas else 0.0),
            mean_proj_radius=(float(np.mean(proj_rads)) if proj_rads else 0.0),
            mean_joint_radius=(float(np.mean(joint_rads)) if joint_rads else 0.0),
        )
        stitched_portfolios.append(summary.to_dict())

    if stitched_rf_vec is not None and stitched_portfolios:
        _apply_multiplicity_metrics(
            stitched_portfolios,
            stitched_excess_by_key,
            rf_daily_vec=stitched_rf_vec,
            bootstrap_block_len=cfg.bootstrap_block_len,
            bootstrap_reps=cfg.bootstrap_reps,
            seed=cfg.seed,
        )

    # Aggregate calibration ladder weighted by evaluation day counts and pooled concatenated step radii.
    first_cal = cast(Mapping[str, Mapping[str, float]], fold_results[0]["calibration_ladder"])
    has_accum = all(isinstance(fr.get("calibration_accum"), Mapping) for fr in fold_results)
    agg_cal: dict[str, dict[str, float]] = {}
    for cal_lvl, rec0 in first_cal.items():
        if has_accum and all(cal_lvl in cast(Mapping[str, Any], fr["calibration_accum"]) for fr in fold_results):
            accums = [cast(Mapping[str, Any], fr["calibration_accum"])[cal_lvl] for fr in fold_results]
            total_eval_days = sum(int(a["n_eval_days"]) for a in accums)
            all_radii = np.concatenate([np.asarray(a["radii"], dtype=np.float64) for a in accums], axis=0)
            all_joint_radii = np.concatenate([np.asarray(a["joint_radii"], dtype=np.float64) for a in accums], axis=0)
            agg_cal[cal_lvl] = {
                "joint_coverage": (
                    float(sum(float(a["joint_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "portfolio_bound_coverage": (
                    float(sum(float(a["opt_port_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "ew_portfolio_bound_coverage": (
                    float(sum(float(a["ew_port_cov_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "avg_radius": float(np.mean(all_radii)) if all_radii.size > 0 else 0.0,
                "avg_joint_radius": float(np.mean(all_joint_radii)) if all_joint_radii.size > 0 else 0.0,
                "radius_std": float(np.std(all_radii, ddof=0)) if all_radii.size > 0 else 0.0,
                "avg_realized_score": (
                    float(sum(float(a["realized_score_sum"]) for a in accums) / total_eval_days)
                    if total_eval_days > 0
                    else 0.0
                ),
                "n_eval_days": float(total_eval_days),
            }
        else:
            recs = [cast(Mapping[str, float], fr["calibration_ladder"][cal_lvl]) for fr in fold_results]
            weights = np.array([max(float(r.get("n_eval_days", 1.0)), 0.0) for r in recs], dtype=np.float64)
            w_sum = float(np.sum(weights))
            norm_w = (weights / w_sum) if w_sum > 0.0 else np.full(len(recs), 1.0 / float(len(recs)), dtype=np.float64)
            cal_merged: dict[str, float] = {}
            for metric_k in rec0:
                if metric_k == "n_eval_days":
                    cal_merged[metric_k] = w_sum
                elif metric_k == "radius_std":
                    means = np.array([float(r["avg_radius"]) for r in recs], dtype=np.float64)
                    stds = np.array([float(r["radius_std"]) for r in recs], dtype=np.float64)
                    pooled_mean = float(np.dot(norm_w, means))
                    pooled_var = float(np.dot(norm_w, stds * stds + (means - pooled_mean) ** 2))
                    cal_merged[metric_k] = math.sqrt(max(pooled_var, 0.0))
                else:
                    vals = np.array([float(r[metric_k]) for r in recs], dtype=np.float64)
                    cal_merged[metric_k] = float(np.dot(norm_w, vals))
            agg_cal[cal_lvl] = cal_merged

    lora_list = [
        cast(Mapping[str, Any], fr["lora_summary"])
        for fr in fold_results
        if fr.get("lora_summary") is not None
    ]
    agg_lora: dict[str, Any] | None = (
        _aggregate_lora_summary_dicts(lora_list) if lora_list else None
    )

    return agg_cal, stitched_portfolios, agg_lora


compute_causal_ewma20_vol = _compute_causal_ewma20_vol
compute_causal_gjr_garch_vol = _compute_causal_gjr_garch_vol

__all__ = [
    "DEFAULT_DSR_N_TRIALS_REF",
    "_compute_causal_ewma20_vol",
    "_compute_causal_gjr_garch_vol",
    "apply_terminal_delisting_haircuts",
    "build_causal_forecast_h_repr",
    "calibrate_causal_projected_1d",
    "compute_causal_ewma20_vol",
    "compute_causal_gjr_garch_vol",
    "compute_correlated_null_dsr",
    "compute_dsr_and_mintrl",
    "compute_effective_n_trials",
    "exact_corr_normal_max",
    "exact_iid_normal_max",
    "extract_daily_simple_returns",
    "extract_trailing_daily_simple_returns",
    "get_default_tbill_rf_daily",
    "ledoit_wolf_sharpe_bootstrap_pvalue",
    "load_rf_daily_csv",
    "resolve_delisting_haircut_map",
    "romano_wolf_stepdown_pairs",
    "romano_wolf_stepdown_pvalues",
    "run_stage2_ablation_backtest",
    "simulate_daily_mtm_backtest",
    "solve_calibration_portfolio_step",
    "stitch_multifold_backtest_summaries",
]
