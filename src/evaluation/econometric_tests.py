"""Econometric backtesting, panel comparison, and multiple-testing suite for Stage 1."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

HACMode = Literal["auto_nw94", "max_horizon_or_floor", "horizon_minus_1"]
VALID_HAC_MODES: tuple[str, ...] = ("auto_nw94", "max_horizon_or_floor", "horizon_minus_1")
CombinationMode = Literal["hmp", "simes", "hommel"]
VALID_COMBINATION_MODES: tuple[str, ...] = ("hmp", "simes", "hommel")
BregmanLossType = Literal["mse", "crps"]
VALID_BREGMAN_LOSS_TYPES: tuple[str, ...] = ("mse", "crps")


def _validate_hits(hits: np.ndarray) -> np.ndarray:
    arr = np.asarray(hits)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"hits must be a non-empty 1D array, got shape {arr.shape}")
    return (arr > 0.5).astype(bool) if np.issubdtype(arr.dtype, np.floating) else arr.astype(bool)


def _validate_beta(beta: float) -> float:
    b = float(beta)
    if not (0.0 < b < 1.0):
        raise ValueError(f"beta must lie strictly in (0, 1), got {beta}")
    return b


def _xlog_ratio(count: np.ndarray | float, num: np.ndarray | float, denom: np.ndarray | float) -> np.ndarray:
    c, n, d = np.asarray(count, dtype=np.float64), np.asarray(num, dtype=np.float64), np.asarray(denom, dtype=np.float64)
    safe = np.where((c > 0.0) & (n > 0.0) & (d > 0.0), n / np.maximum(d, 1e-300), 1.0)
    return np.where(c > 0.0, c * np.log(safe), 0.0)


def _lr_uc_batch(hits_batch: np.ndarray, beta: float) -> np.ndarray:
    n = hits_batch.shape[-1]
    n1 = hits_batch.sum(axis=-1).astype(np.float64)
    n0 = float(n) - n1
    ll_alt = _xlog_ratio(n1, n1, float(n)) + _xlog_ratio(n0, n0, float(n))
    return np.maximum(2.0 * (ll_alt - (n1 * math.log(beta) + n0 * math.log(1.0 - beta))), 0.0)


def _lr_ind_batch(hits_batch: np.ndarray) -> np.ndarray:
    if hits_batch.shape[-1] < 2:
        return np.zeros(hits_batch.shape[:-1], dtype=np.float64)
    prev, curr = hits_batch[..., :-1], hits_batch[..., 1:]
    n11, n10 = (prev & curr).sum(axis=-1).astype(np.float64), (prev & ~curr).sum(axis=-1).astype(np.float64)
    n01, n00 = (~prev & curr).sum(axis=-1).astype(np.float64), (~prev & ~curr).sum(axis=-1).astype(np.float64)
    n0x, n1x, nx0, nx1, n_tr = n00 + n01, n10 + n11, n00 + n10, n01 + n11, float(hits_batch.shape[-1] - 1)
    ll_alt = _xlog_ratio(n00, n00, n0x) + _xlog_ratio(n01, n01, n0x) + _xlog_ratio(n10, n10, n1x) + _xlog_ratio(n11, n11, n1x)
    ll_null = _xlog_ratio(nx0, nx0, n_tr) + _xlog_ratio(nx1, nx1, n_tr)
    return np.maximum(2.0 * (ll_alt - ll_null), 0.0)


def _dq_stats_batch(hits_batch: np.ndarray, forecast_var: np.ndarray | None, beta: float, n_lags: int) -> tuple[np.ndarray, int]:
    bsz, n = hits_batch.shape
    p = min(max(int(n_lags), 1), max(n - 2, 0))
    if n <= p + 1:
        return np.zeros(bsz, dtype=np.float64), 0
    centered = hits_batch.astype(np.float64) - beta
    y_vec = centered[:, p:]
    n_eff = y_vec.shape[1]
    cols: list[np.ndarray] = [np.ones((bsz, n_eff), dtype=np.float64), *(centered[:, p - lag : n - lag] for lag in range(1, p + 1))]
    if forecast_var is not None:
        var_arr = np.asarray(forecast_var, dtype=np.float64)
        if var_arr.shape != (n,):
            raise ValueError(f"Expected forecast_var shape ({n},), got {var_arr.shape}")
        cols.append(np.broadcast_to(var_arr[p:][None, :], (bsz, n_eff)))
    x_mat = np.stack(cols, axis=-1)
    xtx = np.einsum("bti,btj->bij", x_mat, x_mat)
    xty = np.einsum("bti,bt->bi", x_mat, y_vec)
    delta = np.linalg.pinv(xtx, rcond=1e-12) @ xty[..., None]
    dq = np.maximum(np.einsum("bi,bi->b", xty, delta[..., 0]) / (beta * (1.0 - beta)), 0.0)
    return dq, int(np.linalg.matrix_rank(x_mat[0]))


def kupiec_lr_uc(hits: np.ndarray, *, beta: float = 0.05) -> dict[str, float]:
    """Kupiec (1995) unconditional coverage likelihood-ratio test ``LR_uc ~ chi2(1)``."""
    b, h_arr = _validate_beta(beta), _validate_hits(hits)
    stat = float(_lr_uc_batch(h_arr, b))
    n1 = int(h_arr.sum())
    return {"statistic": stat, "p_value": float(stats.chi2.sf(stat, df=1)), "hit_rate": float(n1 / h_arr.size), "n_hits": float(n1), "n_obs": float(h_arr.size)}


def christoffersen_lr_cc(hits: np.ndarray, *, beta: float = 0.05) -> dict[str, float]:
    """Christoffersen (1998) conditional coverage test ``LR_cc = LR_uc + LR_ind ~ chi2(2)``."""
    b, h_arr = _validate_beta(beta), _validate_hits(hits)
    lr_uc, lr_ind = float(_lr_uc_batch(h_arr, b)), float(_lr_ind_batch(h_arr))
    lr_cc = lr_uc + lr_ind
    return {"statistic": lr_cc, "lr_uc": lr_uc, "lr_ind": lr_ind, "p_value": float(stats.chi2.sf(lr_cc, df=2)), "hit_rate": float(h_arr.mean()), "n_obs": float(h_arr.size)}


def _resolve_fold_segments(n: int, fold_boundaries: Sequence[int] | None) -> list[tuple[int, int]]:
    if n <= 0:
        return []
    if fold_boundaries is None:
        return [(0, n)]
    cuts: list[int] = []
    for raw_b in fold_boundaries:
        b = int(raw_b)
        if not (0 <= b <= n):
            raise ValueError(f"fold boundary {b} out of range [0, {n}]")
        cuts.append(b)
    pts = sorted({0, n, *cuts})
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] > pts[i]]


def _remap_fold_boundaries(keep: np.ndarray, fold_boundaries: Sequence[int] | None) -> list[int] | None:
    if fold_boundaries is None:
        return None
    n_orig = int(keep.size)
    prefix = np.concatenate(([0], np.cumsum(keep.astype(np.int64))))
    remapped: list[int] = []
    for raw_b in fold_boundaries:
        b = int(raw_b)
        if not (0 <= b <= n_orig):
            raise ValueError(f"fold boundary {b} out of range [0, {n_orig}]")
        remapped.append(int(prefix[b]))
    return remapped


def _patton_politis_white_block_len(
    mat: np.ndarray, *, horizon: int = 1, fold_boundaries: Sequence[int] | None = None,
    stationary: bool = False,
) -> int:
    """Patton, Politis & White (2009) automatic block length floored at ``max(2 * horizon, 15)``."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    t_len, n_cols = arr.shape
    floor = min(max(2 * max(int(horizon), 1), 15), max(t_len, 1))
    if t_len < 8:
        return max(1, floor)
    segs = _resolve_fold_segments(t_len, fold_boundaries)
    max_seg = max(e - s for s, e in segs) if segs else t_len
    m_max = min(max(max_seg // 4, 2), 25)
    k_n = max(5, int(math.sqrt(max(math.log10(float(t_len)), 1.0))))
    c_thresh = 2.0 * math.sqrt(math.log10(float(t_len)) / float(t_len))
    d_coef = 2.0 if stationary else (4.0 / 3.0)
    # Cross-model demeaned series avoids common volatility factor inflating block length
    work = (arr - np.mean(arr, axis=1, keepdims=True)) if n_cols >= 2 else arr
    b_opts: list[float] = []
    for col in range(work.shape[1]):
        x = work[:, col]
        xc = x - float(np.mean(x))
        r0 = float(np.dot(xc, xc) / float(t_len))
        if r0 <= 1e-15:
            continue
        max_lag = min(m_max + k_n, max_seg - 1)
        if max_lag < 1:
            continue
        gammas = np.empty(max_lag, dtype=np.float64)
        for lag in range(1, max_lag + 1):
            cov_s = 0.0
            for s, e in segs:
                if e - s > lag:
                    cov_s += float(np.dot(xc[s + lag : e], xc[s : e - lag]))
            gammas[lag - 1] = cov_s / float(t_len)
        rhos = np.abs(gammas / r0)
        m_star = m_max
        for m in range(1, min(m_max, max_lag) + 1):
            hi = min(m + k_n, max_lag)
            if hi > m and bool(np.all(rhos[m:hi] < c_thresh)):
                m_star = m
                break
        m_band = min(max(2 * m_star, 1), max_lag)
        ks = np.arange(1, m_band + 1, dtype=np.float64)
        u = ks / float(m_band)
        weights = np.where(u <= 0.5, 1.0, np.where(u <= 1.0, 2.0 * (1.0 - u), 0.0))
        g_hat = r0 + 2.0 * float(np.sum(weights * gammas[:m_band]))
        g_deriv = 2.0 * float(np.sum(weights * ks * gammas[:m_band]))
        if g_hat > 1e-15:
            d_hat = d_coef * (g_hat ** 2)
            b_hat = ((2.0 * (g_deriv ** 2)) / d_hat) ** (1.0 / 3.0) * (float(t_len) ** (1.0 / 3.0))
            if math.isfinite(b_hat) and b_hat > 0.0:
                b_opts.append(b_hat)
    if not b_opts:
        return floor
    cap = max(floor, min(max_seg, max(t_len // 3, floor)))
    return int(np.clip(math.ceil(max(b_opts)), floor, cap))


def _stationary_bootstrap_means(
    values: np.ndarray, *, n_boot: int, block_len: int,
    fold_boundaries: Sequence[int] | None = None, rng: np.random.Generator,
) -> np.ndarray:
    """Fast exact Politis-Romano (1994) stationary bootstrap means within fold segments."""
    t_len = int(values.size)
    segs = _resolve_fold_segments(t_len, fold_boundaries)
    totals = np.zeros(n_boot, dtype=np.float64)
    for s, e in segs:
        seg = values[s:e]
        l_seg = int(seg.size)
        b_s = max(1, min(int(block_len), l_seg))
        p_restart = 1.0 / float(b_s)
        seg_total = float(np.sum(seg))
        cs = np.concatenate(([0.0], np.cumsum(np.concatenate((seg, seg)))))
        filled = np.zeros(n_boot, dtype=np.int64)
        seg_sums = np.zeros(n_boot, dtype=np.float64)
        active = np.arange(n_boot, dtype=np.int64)
        while active.size > 0:
            rem = l_seg - filled[active]
            starts = rng.integers(0, l_seg, size=active.size)
            lens = np.minimum(rng.geometric(p_restart, size=active.size), rem)
            q_full = lens // l_seg
            r_part = lens - q_full * l_seg
            seg_sums[active] += q_full * seg_total + (cs[starts + r_part] - cs[starts])
            filled[active] += lens
            active = active[filled[active] < l_seg]
        totals += seg_sums
    return totals / float(t_len)


def dynamic_quantile_oos_test(
    hits: np.ndarray, forecast_var: np.ndarray | None = None, *, beta: float = 0.05, n_lags: int = 4
) -> dict[str, float]:
    """Engle & Manganelli (2004) Eq. (7)-(11) out-of-sample Dynamic Quantile (``DQ_OOS``) test.

    Falls back to exact binomial Kupiec ``LR_uc`` whenever ``hits.sum() <= 1`` or the
    design matrix is rank-deficient so zero-hit sequences never falsely auto-pass.
    """
    b, h_arr = _validate_beta(beta), _validate_hits(hits)
    dq_arr, df = _dq_stats_batch(h_arr[None, :], forecast_var, b, n_lags=n_lags)
    stat = float(dq_arr[0])
    p_eff = min(max(int(n_lags), 1), max(h_arr.size - 2, 0))
    n_eff = max(h_arr.size - p_eff, 0)
    req_df = p_eff + 1 + (1 if forecast_var is not None else 0)
    if int(h_arr.sum()) <= 1 or df < req_df:
        uc_stat = float(_lr_uc_batch(h_arr, b))
        return {"statistic": uc_stat, "p_value": _exact_uc_pvalue(uc_stat, int(h_arr.size), b), "df": float(df), "n_obs": float(n_eff), "fallback": 1.0}
    return {"statistic": stat, "p_value": float(stats.chi2.sf(stat, df=df)) if df > 0 else 1.0, "df": float(df), "n_obs": float(n_eff), "fallback": 0.0}


engle_manganelli_dq = dynamic_quantile_oos_test


def wilson_hmp(p_values: Sequence[float] | np.ndarray, weights: Sequence[float] | np.ndarray | None = None) -> float:
    """Wilson (2019) Landau-calibrated Harmonic Mean P-value (HMP) using SciPy Nolan ``S1``."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(f"p_values must be a non-empty 1D sequence, got shape {p_arr.shape}")
    p_safe = np.clip(p_arr, 1e-15, 1.0)
    l_cnt = int(p_safe.size)
    if weights is None:
        w_norm = np.full(l_cnt, 1.0 / float(l_cnt), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != p_safe.shape or np.any(w_arr < 0.0) or np.sum(w_arr) <= 0.0:
            raise ValueError("weights must be non-negative, match p_values shape, and sum > 0")
        w_norm = w_arr / float(np.sum(w_arr))
    if l_cnt == 1:
        return float(p_safe[0])
    if int(np.count_nonzero(w_norm)) == 1:
        return float(p_safe[w_norm > 0.0][0])
    # S = L / p_hmp = L * sum(w_norm / p_i) follows alpha=1, beta=1 stable under Nolan S1
    l_f = float(l_cnt)
    stat_s = l_f * float(np.sum(w_norm / p_safe))
    loc = l_f * (math.log(l_f) + 1.0 - float(np.euler_gamma) + math.log(math.pi / 2.0))
    scale = l_f * math.pi / 2.0
    p_cal = float(stats.levy_stable.sf(stat_s, alpha=1.0, beta=1.0, loc=loc, scale=scale))
    if not math.isfinite(p_cal):
        return float(np.clip(1.0 / float(np.sum(w_norm / p_safe)), 0.0, 1.0))
    return float(np.clip(p_cal, 0.0, 1.0))


def _simes_pvalue(p_values: Sequence[float] | np.ndarray) -> float:
    p_sorted = np.sort(np.clip(np.asarray(p_values, dtype=np.float64), 1e-15, 1.0))
    m = int(p_sorted.size)
    if m == 0:
        raise ValueError("p_values must be non-empty")
    ranks = np.arange(1, m + 1, dtype=np.float64)
    return float(np.clip(float(np.min((float(m) / ranks) * p_sorted)), 0.0, 1.0))


def _hommel_pvalue(p_values: Sequence[float] | np.ndarray) -> float:
    """Hommel (1983) arbitrary-dependence harmonic-adjusted Simes global p-value."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = int(p_arr.size)
    if m == 0:
        raise ValueError("p_values must be non-empty")
    if m == 1:
        return float(np.clip(p_arr[0], 0.0, 1.0))
    h_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    return float(np.clip(h_m * _simes_pvalue(p_arr), 0.0, 1.0))


def _exact_uc_pvalue(obs_stat: float, n: int, beta: float) -> float:
    ks = np.arange(n + 1, dtype=np.float64)
    n0 = float(n) - ks
    lr_all = np.maximum(2.0 * (_xlog_ratio(ks, ks, float(n)) + _xlog_ratio(n0, n0, float(n)) - (ks * math.log(beta) + n0 * math.log(1.0 - beta))), 0.0)
    pmf = stats.binom.pmf(np.arange(n + 1), n=n, p=beta)
    return float(np.clip(float(np.sum(pmf[lr_all >= obs_stat - 1e-12])), 0.0, 1.0))


def non_overlapping_hmp_test(
    hits: np.ndarray, *, horizon: int = 1, test_type: str = "uc", beta: float = 0.05,
    forecast_var: np.ndarray | None = None, n_lags: int = 4, n_mc: int = 2500, seed: int = 42,
    combination_mode: CombinationMode = "hommel",
) -> dict[str, Any]:
    """Non-overlapping subsample coverage backtest aggregated via Hommel, Simes, or Wilson HMP."""
    b, h_arr, h_int = _validate_beta(beta), _validate_hits(hits), int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    mode = test_type.lower()
    if mode not in {"uc", "cc", "dq"}:
        raise ValueError(f"test_type must be one of 'uc', 'cc', 'dq', got {test_type!r}")
    comb_mode = combination_mode.lower()
    if comb_mode not in VALID_COMBINATION_MODES:
        raise ValueError(f"combination_mode must be one of {VALID_COMBINATION_MODES}, got {combination_mode!r}")
    var_arr = None if forecast_var is None else np.asarray(forecast_var, dtype=np.float64)
    if var_arr is not None and var_arr.shape != h_arr.shape:
        raise ValueError(f"forecast_var shape {var_arr.shape} must match hits shape {h_arr.shape}")

    rng = np.random.default_rng(seed)
    offset_p_values, offset_stats = [], []
    n_dq_fallbacks = 0
    mc_cc: dict[int, np.ndarray] = {}
    mc_dq: dict[int, np.ndarray] = {}
    for t0 in range(h_int):
        sub_hits = h_arr[t0::h_int]
        if (n_sub := sub_hits.size) == 0:
            continue
        sub_var = var_arr[t0::h_int] if var_arr is not None else None
        if mode == "uc":
            obs = float(_lr_uc_batch(sub_hits, b))
            p_t0 = _exact_uc_pvalue(obs, n_sub, b)
        elif mode == "cc":
            obs = float(_lr_uc_batch(sub_hits, b) + _lr_ind_batch(sub_hits))
            if n_sub not in mc_cc:
                draws = rng.random((n_mc, n_sub)) < b
                mc_cc[n_sub] = _lr_uc_batch(draws, b) + _lr_ind_batch(draws)
            p_t0 = float((1 + np.sum(mc_cc[n_sub] >= obs - 1e-12)) / (n_mc + 1))
        else:
            dq_obs_arr, df_obs = _dq_stats_batch(sub_hits[None, :], sub_var, b, n_lags=n_lags)
            p_eff = min(max(int(n_lags), 1), max(n_sub - 2, 0))
            req_df = p_eff + 1 + (1 if sub_var is not None else 0)
            if int(sub_hits.sum()) <= 1 or df_obs < req_df:
                obs = float(_lr_uc_batch(sub_hits, b))
                p_t0 = _exact_uc_pvalue(obs, n_sub, b)
                n_dq_fallbacks += 1
            else:
                obs = float(dq_obs_arr[0])
                if sub_var is None:
                    if n_sub not in mc_dq:
                        mc_dq[n_sub], _ = _dq_stats_batch(rng.random((n_mc, n_sub)) < b, None, b, n_lags=n_lags)
                    null_stats = mc_dq[n_sub]
                else:
                    null_stats, _ = _dq_stats_batch(rng.random((n_mc, n_sub)) < b, sub_var, b, n_lags=n_lags)
                p_t0 = float((1 + np.sum(null_stats >= obs - 1e-12)) / (n_mc + 1))
        offset_stats.append(obs)
        offset_p_values.append(p_t0)
    if not offset_p_values:
        raise ValueError("No non-empty non-overlapping subsamples available")
    if comb_mode == "hmp":
        p_comb = wilson_hmp(offset_p_values)
    elif comb_mode == "simes":
        p_comb = _simes_pvalue(offset_p_values)
    else:
        p_comb = _hommel_pvalue(offset_p_values)
    return {
        "p_value": p_comb, "mean_statistic": float(np.mean(offset_stats)),
        "min_offset_p": float(np.min(offset_p_values)), "max_offset_p": float(np.max(offset_p_values)),
        "offset_p_values": offset_p_values, "horizon": h_int, "n_subsamples": len(offset_p_values),
        "test_type": mode, "combination_mode": comb_mode, "n_dq_fallbacks": n_dq_fallbacks,
    }


def select_newey_west_1994_lags(
    x: np.ndarray, *, horizon: int = 1, hac_mode: HACMode = "auto_nw94",
    explicit_lags: int | None = None, fold_boundaries: Sequence[int] | None = None,
) -> int:
    """Newey & West (1994, RES 61(4)) automatic Bartlett-kernel plug-in lag selector."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"x must be a non-empty 1D array, got shape {arr.shape}")
    h_int = int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if hac_mode not in VALID_HAC_MODES:
        raise ValueError(f"Unsupported hac_mode {hac_mode!r}; expected {VALID_HAC_MODES}")
    n = int(arr.size)
    max_possible = max(n - 1, 0)
    if explicit_lags is not None:
        return min(max(int(explicit_lags), 0), max_possible)
    if hac_mode == "horizon_minus_1":
        return min(max(h_int - 1, 0), max_possible)
    if hac_mode == "max_horizon_or_floor":
        return min(max(h_int - 1, 5), max_possible)
    if n <= 1:
        return 0
    segs = _resolve_fold_segments(n, fold_boundaries)
    xc = arr - float(np.mean(arr))
    base_lag = math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0)))
    m = min(max(base_lag, 1), max_possible)
    s0 = float(np.dot(xc, xc) / float(n))
    s1 = 0.0
    for j in range(1, m + 1):
        cov_sum = 0.0
        for s, e in segs:
            if e - s > j:
                cov_sum += float(np.dot(xc[s + j : e], xc[s : e - j]))
        gj = cov_sum / float(n)
        s0 += 2.0 * gj
        s1 += 2.0 * float(j) * gj
    if abs(s0) <= 1e-15:
        l_plug = base_lag
    else:
        c_nw = 1.1447 * (((s1 / s0) ** 2) ** (1.0 / 3.0))
        l_plug = math.floor(c_nw * (float(n) ** (1.0 / 3.0)))
    l_min = min(max(h_int - 1, 5), max_possible)
    l_max = max(l_min, min(25, n // 4)) if n >= 20 else max_possible
    return int(np.clip(l_plug, l_min, l_max))


def newey_west_hac_var(
    x: np.ndarray, *, lags: int | None = None, fold_boundaries: Sequence[int] | None = None,
) -> float:
    """Newey & West (1987) Bartlett-kernel HAC long-run variance estimator for 1D series."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"x must be a non-empty 1D array, got shape {arr.shape}")
    n = arr.size
    max_lag = min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1) if lags is None else min(max(int(lags), 0), n - 1)
    segs = _resolve_fold_segments(n, fold_boundaries)
    xc = arr - np.mean(arr)
    lrv = float(np.dot(xc, xc) / n)
    for lag in range(1, max_lag + 1):
        cov_sum = 0.0
        for s, e in segs:
            if e - s > lag:
                cov_sum += float(np.dot(xc[s + lag : e], xc[s : e - lag]))
        lrv += 2.0 * (1.0 - (lag / (max_lag + 1.0))) * (cov_sum / n)
    return max(lrv, 0.0)


def _newey_west_hac_cov(
    mat: np.ndarray, *, lags: int, fold_boundaries: Sequence[int] | None = None,
) -> np.ndarray:
    n = mat.shape[0]
    max_lag = min(max(int(lags), 0), n - 1)
    segs = _resolve_fold_segments(n, fold_boundaries)
    mc = mat - np.mean(mat, axis=0, keepdims=True)
    omega = (mc.T @ mc) / float(n)
    for lag in range(1, max_lag + 1):
        gamma = np.zeros((mc.shape[1], mc.shape[1]), dtype=np.float64)
        for s, e in segs:
            if e - s > lag:
                gamma = gamma + (mc[s + lag : e].T @ mc[s : e - lag])
        omega = omega + (1.0 - (lag / (max_lag + 1.0))) * ((gamma + gamma.T) / float(n))
    return 0.5 * (omega + omega.T)


def acerbi_szekely_z2(
    y: np.ndarray, var_q: np.ndarray, es_pos: np.ndarray, *, beta: float = 0.05,
    horizon: int = 1, eps: float = 1e-8, hac_mode: HACMode = "auto_nw94", lags: int | None = None,
    fold_boundaries: Sequence[int] | None = None, n_boot: int = 5000, block_len: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Acerbi & Szekely (2014) strictly one-sided left-tail ES backtest (``H1: Z2 < 0``)."""
    b = _validate_beta(beta)
    y_arr, v_arr, es_arr = np.asarray(y, dtype=np.float64), np.asarray(var_q, dtype=np.float64), np.maximum(np.asarray(es_pos, dtype=np.float64), float(eps))
    if y_arr.ndim != 1 or v_arr.shape != y_arr.shape or es_arr.shape != y_arr.shape or y_arr.size < 2:
        raise ValueError("y, var_q, es_pos must be 1D arrays of equal length >= 2")
    hits = (y_arr < v_arr).astype(np.float64)
    z_terms = (y_arr * hits) / (b * es_arr) + 1.0
    z2_stat = float(np.mean(z_terms))
    eff_lags = select_newey_west_1994_lags(z_terms, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags, fold_boundaries=fold_boundaries)
    se = math.sqrt(newey_west_hac_var(z_terms, lags=eff_lags, fold_boundaries=fold_boundaries) / float(y_arr.size))
    if se <= 1e-15:
        p_val = 1.0 if z2_stat >= 0.0 else 0.0
        t_stat = 0.0 if abs(z2_stat) <= 1e-15 else (-math.inf if z2_stat < 0.0 else math.inf)
    else:
        t_stat = z2_stat / se
        p_val = float(stats.t.cdf(t_stat, df=y_arr.size - 1))
    eff_b_len = _patton_politis_white_block_len(z_terms, horizon=horizon, fold_boundaries=fold_boundaries, stationary=True) if block_len is None else max(int(block_len), 1)
    if int(n_boot) > 0:
        rng = np.random.default_rng(seed)
        z_centered = z_terms - z2_stat
        boot_means = _stationary_bootstrap_means(z_centered, n_boot=int(n_boot), block_len=eff_b_len, fold_boundaries=fold_boundaries, rng=rng)
        z2_boot_p = float((1 + np.sum(boot_means <= z2_stat + 1e-12)) / (int(n_boot) + 1))
    else:
        z2_boot_p = p_val
    return {
        "statistic": z2_stat, "t_stat": float(t_stat), "p_value": p_val, "z2_boot_pvalue": float(np.clip(z2_boot_p, 0.0, 1.0)),
        "hit_rate": float(np.mean(hits)), "n_obs": float(y_arr.size), "lags": float(eff_lags), "block_len": float(eff_b_len),
    }


def _combine_pvalues(p_values: Sequence[float] | np.ndarray, combination_mode: str) -> float:
    comb_mode = combination_mode.lower()
    if comb_mode == "hmp":
        return wilson_hmp(p_values)
    if comb_mode == "simes":
        return _simes_pvalue(p_values)
    if comb_mode == "hommel":
        return _hommel_pvalue(p_values)
    raise ValueError(f"combination_mode must be one of {VALID_COMBINATION_MODES}, got {combination_mode!r}")


def acerbi_szekely_z2_nonoverlapping(
    y: np.ndarray, var_q: np.ndarray, es_pos: np.ndarray, *, beta: float = 0.05,
    horizon: int = 1, eps: float = 1e-8, n_boot: int = 2500, block_len: int | None = None,
    seed: int = 42, combination_mode: CombinationMode = "hommel",
    fold_boundaries: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Stride-``h`` non-overlapping subsampling of Acerbi & Székely (2014) ``Z2`` ES backtest.

    Partitions ``(y, var_q, es_pos)`` into ``h`` disjoint stride-``h`` phase-offset
    subseries so multi-step forecast errors are non-overlapping, runs ``acerbi_szekely_z2``
    per offset with ``lags=0`` and ``block_len=1`` (by default), and combines offset
    p-values across phase offsets via Hommel (1983), Simes (1986), or Wilson (2019) HMP
    (controlled by ``combination_mode``; also reporting ``median_p_value``,
    ``median_boot_pvalue``, and mean ``Z2``).
    """
    b = _validate_beta(beta)
    h_int = int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    comb_mode = combination_mode.lower()
    if comb_mode not in VALID_COMBINATION_MODES:
        raise ValueError(f"combination_mode must be one of {VALID_COMBINATION_MODES}, got {combination_mode!r}")
    y_arr = np.asarray(y, dtype=np.float64)
    v_arr = np.asarray(var_q, dtype=np.float64)
    es_arr = np.asarray(es_pos, dtype=np.float64)
    if y_arr.ndim != 1 or v_arr.shape != y_arr.shape or es_arr.shape != y_arr.shape or y_arr.size < 2:
        raise ValueError("y, var_q, es_pos must be 1D arrays of equal length >= 2")

    eff_b_len = 1 if block_len is None else max(int(block_len), 1)
    offset_stats: list[float] = []
    offset_p_values: list[float] = []
    offset_boot_p_values: list[float] = []
    for t0 in range(h_int):
        y_sub = y_arr[t0::h_int]
        if y_sub.size < 2:
            continue
        v_sub = v_arr[t0::h_int]
        es_sub = es_arr[t0::h_int]
        offset_bounds: list[int] | None = None
        if fold_boundaries is not None:
            keep_mask = np.zeros(y_arr.size, dtype=bool)
            keep_mask[t0::h_int] = True
            offset_bounds = _remap_fold_boundaries(keep_mask, fold_boundaries)
        res_t0 = acerbi_szekely_z2(
            y_sub, v_sub, es_sub, beta=b, horizon=1, eps=eps,
            hac_mode="horizon_minus_1", lags=0, fold_boundaries=offset_bounds,
            n_boot=int(n_boot), block_len=eff_b_len, seed=int(seed) + t0 * 31,
        )
        offset_stats.append(float(res_t0["statistic"]))
        offset_p_values.append(float(res_t0["p_value"]))
        offset_boot_p_values.append(float(res_t0["z2_boot_pvalue"]))

    if not offset_stats:
        raise ValueError(f"Insufficient observations (n={y_arr.size}) for non-overlapping stride-{h_int} Z2")

    return {
        "statistic": float(np.mean(offset_stats)),
        "p_value": _combine_pvalues(offset_p_values, comb_mode),
        "z2_boot_pvalue": _combine_pvalues(offset_boot_p_values, comb_mode),
        "median_p_value": float(np.median(offset_p_values)),
        "median_boot_pvalue": float(np.median(offset_boot_p_values)),
        "offset_statistics": offset_stats,
        "offset_p_values": offset_p_values,
        "offset_boot_p_values": offset_boot_p_values,
        "horizon": h_int,
        "n_subsamples": len(offset_stats),
        "combination_mode": comb_mode,
    }


def _crps_quantile_bregman_divergence(
    pred_a: np.ndarray, pred_b: np.ndarray, quantiles: Sequence[float],
) -> np.ndarray:
    """Exact integrated Bregman divergence ``int (F_a(z) - F_b(z))^2 dz`` on merged quantile knots.

    Uses the discrete step CDF whose point masses match the composite trapezoidal CRPS
    quadrature weights over strictly increasing quantile levels ``quantiles``.
    """
    taus = np.asarray([float(q) for q in quantiles], dtype=np.float64)
    if taus.ndim != 1 or taus.size == 0 or np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError("quantiles must be a non-empty 1D sequence strictly in (0, 1)")
    if taus.size > 1 and np.any(np.diff(taus) <= 0.0):
        raise ValueError(f"quantiles must be strictly increasing, got {taus.tolist()}")
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    if pa.shape != pb.shape or pa.ndim < 1 or pa.shape[-1] != taus.size:
        raise ValueError(f"pred_a/pred_b shape {pa.shape} incompatible with quantiles len={taus.size}")

    q_len = int(taus.size)
    finite_mask = np.all(np.isfinite(pa), axis=-1) & np.all(np.isfinite(pb), axis=-1)
    pa_safe = np.maximum.accumulate(np.sort(np.where(finite_mask[..., None], pa, 0.0), axis=-1), axis=-1)
    pb_safe = np.maximum.accumulate(np.sort(np.where(finite_mask[..., None], pb, 0.0), axis=-1), axis=-1)

    orig_shape = pa_safe.shape[:-1]
    pa_flat = pa_safe.reshape(-1, q_len)
    pb_flat = pb_safe.reshape(-1, q_len)
    n_rows = int(pa_flat.shape[0])
    out_flat = np.empty(n_rows, dtype=np.float64)

    # Exact analytical integration of int (F_a(x) - F_b(x))^2 dx where F_a, F_b are continuous
    # piecewise-linear CDFs interpolating (q_j, tau_j), clamped to 0 for x < q_0 and 1 for x >= q_{Q-1}.
    chunk_rows = 4096
    is_a_template = np.concatenate((np.ones(q_len, dtype=np.int64), np.zeros(q_len, dtype=np.int64)))
    is_b_template = 1 - is_a_template
    def _eval_pwl(
        q_arr: np.ndarray,
        j_idx: np.ndarray,
        xl: np.ndarray,
        xr: np.ndarray,
        pm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if q_len == 1:
            f_val = np.where(j_idx == 0, 0.0, 1.0)
            return f_val, f_val
        lo = np.clip(j_idx - 1, 0, q_len - 1)
        hi = np.clip(j_idx, 0, q_len - 1)
        q_lo = np.take_along_axis(q_arr, lo, axis=-1)
        q_hi = np.take_along_axis(q_arr, hi, axis=-1)
        t_lo = taus[lo]
        t_hi = taus[hi]
        interior = (j_idx > 0) & (j_idx < q_len) & pm
        span = np.where(interior & (q_hi > q_lo), q_hi - q_lo, 1.0)
        slope = np.where(interior & (q_hi > q_lo), (t_hi - t_lo) / span, 0.0)
        f_l = np.where(j_idx == 0, 0.0, np.where(j_idx == q_len, 1.0, t_lo + slope * (xl - q_lo)))
        f_r = np.where(j_idx == 0, 0.0, np.where(j_idx == q_len, 1.0, t_lo + slope * (xr - q_lo)))
        return f_l, f_r

    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        qa = pa_flat[start:end]
        qb = pb_flat[start:end]
        knots = np.concatenate((qa, qb), axis=-1)
        order = np.argsort(knots, axis=-1, kind="mergesort")
        x_sorted = np.take_along_axis(knots, order, axis=-1)
        x_left = x_sorted[:, :-1]
        x_right = x_sorted[:, 1:]
        dx = x_right - x_left
        pos_mask = dx > 0.0

        # For any interval with dx > 0, all knots == x_left lie at <= k and all knots == x_right lie at >= k+1.
        is_a_sorted = is_a_template[order]
        is_b_sorted = is_b_template[order]
        ja = np.cumsum(is_a_sorted, axis=-1)[:, :-1]
        jb = np.cumsum(is_b_sorted, axis=-1)[:, :-1]

        fa_l, fa_r = _eval_pwl(qa, ja, x_left, x_right, pos_mask)
        fb_l, fb_r = _eval_pwl(qb, jb, x_left, x_right, pos_mask)
        d0 = fa_l - fb_l
        d1 = fa_r - fb_r
        out_flat[start:end] = np.sum(
            np.where(pos_mask, (dx / 3.0) * (d0 * d0 + d0 * d1 + d1 * d1), 0.0),
            axis=-1,
        )

    integral = out_flat.reshape(orig_shape)
    return np.asarray(np.where(finite_mask, np.maximum(integral, 0.0), np.nan), dtype=np.float64)


def _cross_sectional_diff_with_keep(
    loss_a: np.ndarray, loss_b: np.ndarray, valid_mask: np.ndarray | None,
    fold_boundaries: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[int] | None]:
    a, b = np.asarray(loss_a, dtype=np.float64), np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"loss_a shape {a.shape} must match loss_b shape {b.shape}")
    diff = a - b
    if diff.ndim == 1:
        keep = np.isfinite(diff)
        if valid_mask is not None:
            m = np.asarray(valid_mask, dtype=bool)
            if m.shape != diff.shape:
                raise ValueError(f"valid_mask shape {m.shape} must match {diff.shape}")
            keep = keep & m
        return diff[keep], _remap_fold_boundaries(keep, fold_boundaries)
    if diff.ndim == 2:
        if valid_mask is not None:
            m = np.asarray(valid_mask, dtype=bool)
            if m.shape != diff.shape:
                raise ValueError(f"valid_mask shape {m.shape} must match {diff.shape}")
            diff = np.where(m, diff, np.nan)
        vc = np.sum(np.isfinite(diff), axis=1)
        keep = vc > 0
        if not np.any(keep):
            raise ValueError("No valid days in panel loss differential")
        return np.nansum(diff[keep], axis=1) / vc[keep], _remap_fold_boundaries(keep, fold_boundaries)
    raise ValueError(f"Expected 1D [T] or 2D [T, N] losses, got shape {diff.shape}")


def _cross_sectional_diff(loss_a: np.ndarray, loss_b: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    d_bar, _ = _cross_sectional_diff_with_keep(loss_a, loss_b, valid_mask, None)
    return d_bar


def panel_diebold_mariano(
    loss_a: np.ndarray, loss_b: np.ndarray, *, horizon: int = 1, alternative: str = "two-sided",
    valid_mask: np.ndarray | None = None, hac_mode: HACMode = "auto_nw94",
    lags: int | None = None, hln_adjust: bool = True,
    fold_boundaries: Sequence[int] | None = None,
) -> dict[str, float]:
    """Cross-sectional panel Diebold-Mariano (1995) test with NW94 HAC and HLN (1997) adjustment."""
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative {alternative!r}")
    d_bar, remapped_bounds = _cross_sectional_diff_with_keep(loss_a, loss_b, valid_mask, fold_boundaries)
    t_len = int(d_bar.size)
    if t_len < 2:
        raise ValueError("Need at least 2 time steps for panel_diebold_mariano")
    eff_lags = select_newey_west_1994_lags(d_bar, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags, fold_boundaries=remapped_bounds)
    d_mean = float(np.mean(d_bar))
    se = math.sqrt(newey_west_hac_var(d_bar, lags=eff_lags, fold_boundaries=remapped_bounds) / float(t_len))
    if hln_adjust:
        h_f, t_f = float(int(horizon)), float(t_len)
        rad = (t_f + 1.0 - 2.0 * h_f + h_f * (h_f - 1.0) / t_f) / t_f
        hln_factor = math.sqrt(rad) if rad > 0.0 else 1.0
    else:
        hln_factor = 1.0
    if se <= 1e-15:
        if abs(d_mean) <= 1e-15:
            dm_raw, dm_stat, p_val = 0.0, 0.0, 1.0
        else:
            dm_raw = math.copysign(1e12, d_mean)
            dm_stat = dm_raw * hln_factor
            p_val = 0.0 if alternative == "two-sided" else ((0.0 if d_mean > 0.0 else 1.0) if alternative == "greater" else (0.0 if d_mean < 0.0 else 1.0))
    else:
        dm_raw = d_mean / se
        dm_stat, df = dm_raw * hln_factor, t_len - 1
        p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=df)) if alternative == "two-sided" else (float(stats.t.sf(dm_stat, df=df)) if alternative == "greater" else float(stats.t.cdf(dm_stat, df=df)))
    return {
        "statistic": float(dm_stat), "dm_raw_statistic": float(dm_raw), "hln_factor": float(hln_factor),
        "p_value": float(np.clip(p_val, 0.0, 1.0)), "mean_diff": d_mean, "hac_se": se,
        "n_days": float(t_len), "lags": float(eff_lags),
    }


def panel_bregman_clark_west(
    loss_a: np.ndarray, loss_b: np.ndarray, *,
    adjustment: np.ndarray | None = None,
    pred_a: np.ndarray | None = None, pred_b: np.ndarray | None = None,
    loss_type: BregmanLossType = "mse",
    quantiles: Sequence[float] | None = None,
    horizon: int = 1, valid_mask: np.ndarray | None = None,
    hac_mode: HACMode = "auto_nw94", lags: int | None = None,
    fold_boundaries: Sequence[int] | None = None,
    allow_nested_population_null: bool = False,
) -> dict[str, float]:
    """One-sided nested proper-score / Bregman Clark-West (2007) predictive ability test.

    Tests ``H0: E[loss_b - loss_a + adj] <= 0`` vs ``H1: E[loss_b - loss_a + adj] > 0``
    (positive statistic favors the larger nested model ``loss_a`` over benchmark ``loss_b``).

    When ``adjustment`` is omitted and ``pred_a`` / ``pred_b`` are supplied:
      - ``loss_type="mse"`` uses ``(pred_a - pred_b)**2`` (strictly restricted to MSE).
      - ``loss_type="crps"`` requires ``quantiles`` and ``pred_a`` / ``pred_b`` shaped
        ``[*loss.shape, Q]``, computing the exact integrated Bregman divergence
        ``int (F_a(z) - F_b(z))^2 dz`` on sorted merged quantile knots.

    .. warning::
       For ``loss_type="crps"``, the ``+D_CRPS(F_a || F_b)`` adjustment is theoretically
       valid ONLY under expanding-window, correctly specified nested population nulls
       (``F_b = F_t^*``, Clark & West 2007) and biases finite/rolling-window misspecified
       comparisons (Giacomini & White 2006; Patton 2020). Unless
       ``allow_nested_population_null=True`` is explicitly passed, calling this function
       with ``loss_type="crps"`` emits a ``UserWarning``.
    """
    if loss_type not in VALID_BREGMAN_LOSS_TYPES:
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected one of {VALID_BREGMAN_LOSS_TYPES}")
    a_arr, b_arr = np.asarray(loss_a, dtype=np.float64), np.asarray(loss_b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"loss_a shape {a_arr.shape} must match loss_b shape {b_arr.shape}")
    if adjustment is not None:
        adj_arr = np.asarray(adjustment, dtype=np.float64)
        if adj_arr.shape != a_arr.shape:
            raise ValueError(f"adjustment shape {adj_arr.shape} must match loss shape {a_arr.shape}")
    elif pred_a is not None and pred_b is not None:
        pa, pb = np.asarray(pred_a, dtype=np.float64), np.asarray(pred_b, dtype=np.float64)
        if pa.shape != pb.shape:
            raise ValueError(f"pred_a shape {pa.shape} must match pred_b shape {pb.shape}")
        if loss_type == "mse":
            if pa.shape != a_arr.shape:
                raise ValueError(
                    f"For loss_type='mse', pred_a/pred_b shape {pa.shape} must match loss shape {a_arr.shape}"
                )
            adj_arr = (pa - pb) ** 2
        else:  # loss_type == "crps"
            if quantiles is None:
                raise ValueError("quantiles must be provided when loss_type='crps' and pred_a/pred_b are supplied")
            if pa.ndim != a_arr.ndim + 1 or pa.shape[:-1] != a_arr.shape:
                raise ValueError(
                    f"For loss_type='crps', expected pred shape (*loss.shape, Q) matching {a_arr.shape}, got {pa.shape}"
                )
            adj_arr = _crps_quantile_bregman_divergence(pa, pb, quantiles)
    else:
        adj_arr = np.zeros_like(a_arr, dtype=np.float64)

    if loss_type == "crps" and not allow_nested_population_null:
        warnings.warn(
            "panel_bregman_clark_west(loss_type='crps'): the +D_CRPS(F_a || F_b) adjustment "
            "is theoretically valid ONLY under expanding-window, correctly specified nested "
            "population nulls (F_b = F_t^*; Clark & West 2007) and biases finite/rolling-window "
            "misspecified comparisons (Giacomini & White 2006; Patton 2020). "
            "Pass allow_nested_population_null=True to acknowledge this assumption.",
            UserWarning,
            stacklevel=2,
        )

    d_cw, remapped_bounds = _cross_sectional_diff_with_keep(b_arr + adj_arr, a_arr, valid_mask, fold_boundaries)
    d_raw, _ = _cross_sectional_diff_with_keep(b_arr, a_arr, valid_mask, None)
    t_len = int(d_cw.size)
    if t_len < 2:
        raise ValueError("Need at least 2 time steps for panel_bregman_clark_west")
    eff_lags = select_newey_west_1994_lags(d_cw, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags, fold_boundaries=remapped_bounds)
    d_mean = float(np.mean(d_cw))
    raw_mean = float(np.mean(d_raw))
    se = math.sqrt(newey_west_hac_var(d_cw, lags=eff_lags, fold_boundaries=remapped_bounds) / float(t_len))
    if se <= 1e-15:
        if abs(d_mean) <= 1e-15:
            cw_stat, p_val = 0.0, 1.0
        else:
            cw_stat = math.copysign(1e12, d_mean)
            p_val = 0.0 if d_mean > 0.0 else 1.0
    else:
        cw_stat = d_mean / se
        p_val = float(stats.norm.sf(cw_stat))
    return {
        "statistic": float(cw_stat), "p_value": float(np.clip(p_val, 0.0, 1.0)),
        "mean_diff": d_mean, "raw_mean_diff": raw_mean, "mean_adjustment": d_mean - raw_mean,
        "hac_se": se, "n_days": float(t_len), "lags": float(eff_lags),
    }


def panel_giacomini_white(
    loss_a: np.ndarray, loss_b: np.ndarray, instruments: np.ndarray | None = None, *,
    horizon: int = 1, valid_mask: np.ndarray | None = None,
    hac_mode: HACMode = "auto_nw94", lags: int | None = None,
    fold_boundaries: Sequence[int] | None = None,
) -> dict[str, float]:
    """Cross-sectional panel Giacomini-White (2006) conditional predictive ability test."""
    d_bar, remapped_bounds = _cross_sectional_diff_with_keep(loss_a, loss_b, valid_mask, fold_boundaries)
    t_len = int(d_bar.size)
    if t_len < 3:
        raise ValueError("Need at least 3 time steps for panel_giacomini_white")
    if instruments is None:
        z_mat = np.ones((t_len, 1), dtype=np.float64)
    else:
        z_raw = np.asarray(instruments, dtype=np.float64)
        z_raw = z_raw[:, None] if z_raw.ndim == 1 else z_raw
        if z_raw.shape[0] != t_len or not np.all(np.isfinite(z_raw)):
            raise ValueError("instruments must be finite with matching time dimension")
        z_mat = z_raw if any(np.allclose(z_raw[:, c], 1.0) for c in range(z_raw.shape[1])) else np.column_stack([np.ones(t_len), z_raw])
    eff_lags = select_newey_west_1994_lags(d_bar, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags, fold_boundaries=remapped_bounds)
    m_mat = z_mat * d_bar[:, None]
    m_bar = np.mean(m_mat, axis=0)
    eigvals, eigvecs = np.linalg.eigh(_newey_west_hac_cov(m_mat, lags=eff_lags, fold_boundaries=remapped_bounds))
    max_ev = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_ev <= 1e-15:
        df, gw_stat, p_val = 0, 0.0, 1.0
    else:
        keep = eigvals > (1e-12 * max_ev)
        df = int(np.sum(keep))
        if df > 0:
            proj = eigvecs[:, keep].T @ m_bar
            gw_stat = max(float(t_len * np.sum((proj**2) / eigvals[keep])), 0.0)
            p_val = float(stats.chi2.sf(gw_stat, df=df))
        else:
            gw_stat, p_val = 0.0, 1.0
    return {"statistic": gw_stat, "p_value": float(np.clip(p_val, 0.0, 1.0)), "df": float(df), "mean_diff": float(np.mean(d_bar)), "n_days": float(t_len), "lags": float(eff_lags)}


def holm_bonferroni(p_values: Sequence[float] | np.ndarray, *, alpha: float = 0.05) -> dict[str, Any]:
    """Step-down Holm-Bonferroni (1979) FWER adjustment."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError("p_values must be a non-empty 1D sequence")
    m = p_arr.size
    order = np.argsort(p_arr, kind="mergesort")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(np.clip(p_arr[order], 0.0, 1.0) * np.arange(m, 0, -1, dtype=np.float64)))
    adj_p = np.empty(m, dtype=np.float64)
    adj_p[order] = adj_sorted
    return {"adjusted_p_values": adj_p, "reject": adj_p <= float(alpha), "alpha": float(alpha)}


def model_confidence_set(
    losses: np.ndarray | dict[str, np.ndarray], *, alpha: float = 0.10, horizon: int = 1,
    n_boot: int = 5000, block_len: int | None = None, statistic: str = "Tmax", seed: int = 42,
    fold_boundaries: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Hansen, Lunde & Nason (2011) Model Confidence Set via fold-seam-aware circular block bootstrap."""
    if not (0.0 < alpha < 1.0) or statistic not in {"Tmax", "TR"}:
        raise ValueError(f"Invalid alpha={alpha} or statistic={statistic!r}")
    if isinstance(losses, dict):
        names = list(losses.keys())
        cols: list[np.ndarray] = []
        for name in names:
            arr = np.asarray(losses[name], dtype=np.float64)
            if arr.ndim == 2:
                fm = np.isfinite(arr)
                vc = np.sum(fm, axis=1)
                arr = np.where(vc > 0, np.sum(np.where(fm, arr, 0.0), axis=1) / np.maximum(vc, 1), np.nan)
            elif arr.ndim != 1:
                raise ValueError(f"Loss series for {name!r} must be 1D or 2D, got {arr.shape}")
            cols.append(arr)
        loss_mat = np.stack(cols, axis=1)
    else:
        loss_mat = np.asarray(losses, dtype=np.float64)
        if loss_mat.ndim != 2:
            raise ValueError(f"losses must be 2D [T, M], got shape {loss_mat.shape}")
        names = [f"model_{i}" for i in range(loss_mat.shape[1])]

    keep_rows = np.all(np.isfinite(loss_mat), axis=1)
    remapped_bounds = _remap_fold_boundaries(keep_rows, fold_boundaries)
    loss_mat = loss_mat[keep_rows]
    t_len, n_models = loss_mat.shape
    if t_len < 2 or n_models < 1:
        raise ValueError(f"Need T >= 2 and M >= 1, got shape {loss_mat.shape}")
    b_len = _patton_politis_white_block_len(loss_mat, horizon=horizon, fold_boundaries=remapped_bounds, stationary=False) if block_len is None else max(int(block_len), 1)
    if n_models == 1:
        return {"mcs_mask": np.array([True], dtype=bool), "mcs_indices": [0], "mcs_names": names, "p_values": np.array([1.0], dtype=np.float64), "p_values_by_name": {names[0]: 1.0}, "elimination_order": [0], "alpha": float(alpha), "block_len": b_len}

    rng = np.random.default_rng(seed)
    segs = _resolve_fold_segments(t_len, remapped_bounds)
    idx_parts: list[np.ndarray] = []
    for s, e in segs:
        l_seg = e - s
        b_s = max(1, min(b_len, l_seg))
        n_blocks = math.ceil(l_seg / b_s)
        starts = rng.integers(0, l_seg, size=(n_boot, n_blocks))
        seg_idx = s + ((starts[:, :, None] + np.arange(b_s, dtype=np.int64)[None, None, :]) % l_seg).reshape(n_boot, n_blocks * b_s)[:, :l_seg]
        idx_parts.append(seg_idx)
    boot_idx = idx_parts[0] if len(idx_parts) == 1 else np.concatenate(idx_parts, axis=1)
    boot_means = np.empty((n_boot, n_models), dtype=np.float64)
    # Chunked mean accumulation caps peak temporary memory for large n_boot * T * M
    chunk = 500
    for start_b in range(0, n_boot, chunk):
        end_b = min(start_b + chunk, n_boot)
        boot_means[start_b:end_b] = loss_mat[boot_idx[start_b:end_b]].mean(axis=1)
    sample_means = loss_mat.mean(axis=0)

    active, elim_order, mcs_pvals, running_max_p = list(range(n_models)), [], np.ones(n_models, dtype=np.float64), 0.0
    while len(active) > 1:
        act_arr = np.asarray(active, dtype=np.int64)
        mu_act, b_act = sample_means[act_arr], boot_means[:, act_arr]
        d_i = mu_act - np.mean(mu_act)
        d_i_boot = b_act - np.mean(b_act, axis=1, keepdims=True)
        var_i = np.mean((d_i_boot - d_i[None, :]) ** 2, axis=0)
        sd_i = np.sqrt(np.maximum(var_i, 1e-15))
        t_i = np.where((var_i <= 1e-15) & (np.abs(d_i) <= 1e-15), 0.0, d_i / sd_i)
        worst_pos = int(np.argmax(t_i))
        if statistic == "Tmax":
            t_boot = np.where(var_i[None, :] <= 1e-15, 0.0, (d_i_boot - d_i[None, :]) / sd_i[None, :])
            obs_stat, boot_stats = float(np.max(t_i)), np.max(t_boot, axis=1)
        else:
            d_ij, d_ij_b = mu_act[:, None] - mu_act[None, :], b_act[:, :, None] - b_act[:, None, :]
            var_ij = np.mean((d_ij_b - d_ij[None, :, :]) ** 2, axis=0)
            sd_ij = np.sqrt(np.maximum(var_ij, 1e-15))
            t_ij = np.where((var_ij <= 1e-15) & (np.abs(d_ij) <= 1e-15), 0.0, d_ij / sd_ij)
            t_b_ij = np.where(var_ij[None, :, :] <= 1e-15, 0.0, (d_ij_b - d_ij[None, :, :]) / sd_ij[None, :, :])
            obs_stat, boot_stats = float(np.max(np.abs(t_ij))), np.max(np.abs(t_b_ij), axis=(1, 2))
        running_max_p = max(running_max_p, float((1 + np.sum(boot_stats >= obs_stat - 1e-12)) / (n_boot + 1)))
        worst_idx = active.pop(worst_pos)
        elim_order.append(worst_idx)
        mcs_pvals[worst_idx] = min(running_max_p, 1.0)
    elim_order.append(active[0])
    mcs_pvals[active[0]] = 1.0
    mcs_mask = mcs_pvals >= float(alpha)
    mcs_indices = [i for i in range(n_models) if bool(mcs_mask[i])]
    return {
        "mcs_mask": mcs_mask, "mcs_indices": mcs_indices, "mcs_names": [names[i] for i in mcs_indices],
        "p_values": mcs_pvals, "p_values_by_name": {names[i]: float(mcs_pvals[i]) for i in range(n_models)},
        "elimination_order": elim_order, "alpha": float(alpha), "block_len": b_len,
    }
