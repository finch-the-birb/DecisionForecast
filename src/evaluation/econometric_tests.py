"""Econometric backtesting, panel comparison, and multiple-testing suite for Stage 1."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from scipy import stats  # type: ignore[import-untyped]

HACMode = Literal["auto_nw94", "max_horizon_or_floor", "horizon_minus_1"]
VALID_HAC_MODES: tuple[str, ...] = ("auto_nw94", "max_horizon_or_floor", "horizon_minus_1")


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


def dynamic_quantile_oos_test(
    hits: np.ndarray, forecast_var: np.ndarray | None = None, *, beta: float = 0.05, n_lags: int = 4
) -> dict[str, float]:
    """Engle & Manganelli (2004) Eq. (7)-(11) out-of-sample Dynamic Quantile (``DQ_OOS``) test."""
    b, h_arr = _validate_beta(beta), _validate_hits(hits)
    dq_arr, df = _dq_stats_batch(h_arr[None, :], forecast_var, b, n_lags=n_lags)
    stat = float(dq_arr[0])
    n_eff = max(h_arr.size - min(max(int(n_lags), 1), max(h_arr.size - 2, 0)), 0)
    return {"statistic": stat, "p_value": float(stats.chi2.sf(stat, df=df)) if df > 0 else 1.0, "df": float(df), "n_obs": float(n_eff)}


engle_manganelli_dq = dynamic_quantile_oos_test


def wilson_hmp(p_values: Sequence[float] | np.ndarray, weights: Sequence[float] | np.ndarray | None = None) -> float:
    """Wilson (2019) Harmonic Mean P-value (HMP) for dependent hypothesis combinations."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(f"p_values must be a non-empty 1D sequence, got shape {p_arr.shape}")
    p_safe = np.clip(p_arr, 1e-15, 1.0)
    if weights is None:
        w_arr = np.full(p_safe.size, 1.0 / p_safe.size, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != p_safe.shape or np.any(w_arr < 0.0) or np.sum(w_arr) <= 0.0:
            raise ValueError("weights must be non-negative, match p_values shape, and sum > 0")
    return float(np.clip(float(np.sum(w_arr) / np.sum(w_arr / p_safe)), 0.0, 1.0))


def _exact_uc_pvalue(obs_stat: float, n: int, beta: float) -> float:
    ks = np.arange(n + 1, dtype=np.float64)
    n0 = float(n) - ks
    lr_all = np.maximum(2.0 * (_xlog_ratio(ks, ks, float(n)) + _xlog_ratio(n0, n0, float(n)) - (ks * math.log(beta) + n0 * math.log(1.0 - beta))), 0.0)
    pmf = stats.binom.pmf(np.arange(n + 1), n=n, p=beta)
    return float(np.clip(float(np.sum(pmf[lr_all >= obs_stat - 1e-12])), 0.0, 1.0))


def non_overlapping_hmp_test(
    hits: np.ndarray, *, horizon: int = 1, test_type: str = "uc", beta: float = 0.05,
    forecast_var: np.ndarray | None = None, n_lags: int = 4, n_mc: int = 2000, seed: int = 42,
) -> dict[str, Any]:
    """Non-overlapping subsample coverage backtest aggregated via Wilson HMP."""
    b, h_arr, h_int = _validate_beta(beta), _validate_hits(hits), int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    mode = test_type.lower()
    if mode not in {"uc", "cc", "dq"}:
        raise ValueError(f"test_type must be one of 'uc', 'cc', 'dq', got {test_type!r}")
    var_arr = None if forecast_var is None else np.asarray(forecast_var, dtype=np.float64)
    if var_arr is not None and var_arr.shape != h_arr.shape:
        raise ValueError(f"forecast_var shape {var_arr.shape} must match hits shape {h_arr.shape}")

    rng = np.random.default_rng(seed)
    offset_p_values, offset_stats = [], []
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
            obs = float(_dq_stats_batch(sub_hits[None, :], sub_var, b, n_lags=n_lags)[0][0])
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
    return {
        "p_value": wilson_hmp(offset_p_values), "mean_statistic": float(np.mean(offset_stats)),
        "min_offset_p": float(np.min(offset_p_values)), "max_offset_p": float(np.max(offset_p_values)),
        "offset_p_values": offset_p_values, "horizon": h_int, "n_subsamples": len(offset_p_values), "test_type": mode,
    }


def select_newey_west_1994_lags(
    x: np.ndarray, *, horizon: int = 1, hac_mode: HACMode = "auto_nw94", explicit_lags: int | None = None,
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
    xc = arr - float(np.mean(arr))
    base_lag = math.floor(4.0 * ((float(n) / 100.0) ** (2.0 / 9.0)))
    m = min(max(base_lag, 1), max_possible)
    s0 = float(np.dot(xc, xc) / float(n))
    s1 = 0.0
    for j in range(1, m + 1):
        gj = float(np.dot(xc[j:], xc[:-j]) / float(n))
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


def newey_west_hac_var(x: np.ndarray, *, lags: int | None = None) -> float:
    """Newey & West (1987) Bartlett-kernel HAC long-run variance estimator for 1D series."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"x must be a non-empty 1D array, got shape {arr.shape}")
    n = arr.size
    max_lag = min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1) if lags is None else min(max(int(lags), 0), n - 1)
    xc = arr - np.mean(arr)
    lrv = float(np.dot(xc, xc) / n)
    for lag in range(1, max_lag + 1):
        lrv += 2.0 * (1.0 - (lag / (max_lag + 1.0))) * float(np.dot(xc[lag:], xc[:-lag]) / n)
    return max(lrv, 0.0)


def _newey_west_hac_cov(mat: np.ndarray, *, lags: int) -> np.ndarray:
    n = mat.shape[0]
    max_lag = min(max(int(lags), 0), n - 1)
    mc = mat - np.mean(mat, axis=0, keepdims=True)
    omega = (mc.T @ mc) / float(n)
    for lag in range(1, max_lag + 1):
        gamma = (mc[lag:].T @ mc[:-lag]) / float(n)
        omega = omega + (1.0 - (lag / (max_lag + 1.0))) * (gamma + gamma.T)
    return 0.5 * (omega + omega.T)


def acerbi_szekely_z2(
    y: np.ndarray, var_q: np.ndarray, es_pos: np.ndarray, *, beta: float = 0.05,
    horizon: int = 1, eps: float = 1e-8, hac_mode: HACMode = "auto_nw94", lags: int | None = None,
) -> dict[str, float]:
    """Acerbi & Szekely (2014) strictly one-sided left-tail ES backtest (``H1: Z2 < 0``)."""
    b = _validate_beta(beta)
    y_arr, v_arr, es_arr = np.asarray(y, dtype=np.float64), np.asarray(var_q, dtype=np.float64), np.maximum(np.asarray(es_pos, dtype=np.float64), float(eps))
    if y_arr.ndim != 1 or v_arr.shape != y_arr.shape or es_arr.shape != y_arr.shape or y_arr.size < 2:
        raise ValueError("y, var_q, es_pos must be 1D arrays of equal length >= 2")
    hits = (y_arr < v_arr).astype(np.float64)
    z_terms = (y_arr * hits) / (b * es_arr) + 1.0
    z2_stat = float(np.mean(z_terms))
    eff_lags = select_newey_west_1994_lags(z_terms, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags)
    se = math.sqrt(newey_west_hac_var(z_terms, lags=eff_lags) / float(y_arr.size))
    if se <= 1e-15:
        p_val = 1.0 if z2_stat >= 0.0 else 0.0
        t_stat = 0.0 if abs(z2_stat) <= 1e-15 else (-math.inf if z2_stat < 0.0 else math.inf)
    else:
        t_stat = z2_stat / se
        p_val = float(stats.t.cdf(t_stat, df=y_arr.size - 1))
    return {"statistic": z2_stat, "t_stat": float(t_stat), "p_value": p_val, "hit_rate": float(np.mean(hits)), "n_obs": float(y_arr.size), "lags": float(eff_lags)}


def _cross_sectional_diff(loss_a: np.ndarray, loss_b: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    a, b = np.asarray(loss_a, dtype=np.float64), np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"loss_a shape {a.shape} must match loss_b shape {b.shape}")
    diff = a - b
    if diff.ndim == 1:
        if valid_mask is not None:
            m = np.asarray(valid_mask, dtype=bool)
            if m.shape != diff.shape:
                raise ValueError(f"valid_mask shape {m.shape} must match {diff.shape}")
            diff = diff[m]
        return diff[np.isfinite(diff)]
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
        return np.nansum(diff[keep], axis=1) / vc[keep]
    raise ValueError(f"Expected 1D [T] or 2D [T, N] losses, got shape {diff.shape}")


def panel_diebold_mariano(
    loss_a: np.ndarray, loss_b: np.ndarray, *, horizon: int = 1, alternative: str = "two-sided",
    valid_mask: np.ndarray | None = None, hac_mode: HACMode = "auto_nw94",
    lags: int | None = None, hln_adjust: bool = True,
) -> dict[str, float]:
    """Cross-sectional panel Diebold-Mariano (1995) test with NW94 HAC and HLN (1997) adjustment."""
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative {alternative!r}")
    d_bar = _cross_sectional_diff(loss_a, loss_b, valid_mask)
    t_len = int(d_bar.size)
    if t_len < 2:
        raise ValueError("Need at least 2 time steps for panel_diebold_mariano")
    eff_lags = select_newey_west_1994_lags(d_bar, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags)
    d_mean = float(np.mean(d_bar))
    se = math.sqrt(newey_west_hac_var(d_bar, lags=eff_lags) / float(t_len))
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


def panel_giacomini_white(
    loss_a: np.ndarray, loss_b: np.ndarray, instruments: np.ndarray | None = None, *,
    horizon: int = 1, valid_mask: np.ndarray | None = None,
    hac_mode: HACMode = "auto_nw94", lags: int | None = None,
) -> dict[str, float]:
    """Cross-sectional panel Giacomini-White (2006) conditional predictive ability test."""
    d_bar = _cross_sectional_diff(loss_a, loss_b, valid_mask)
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
    eff_lags = select_newey_west_1994_lags(d_bar, horizon=horizon, hac_mode=hac_mode, explicit_lags=lags)
    m_mat = z_mat * d_bar[:, None]
    m_bar = np.mean(m_mat, axis=0)
    eigvals, eigvecs = np.linalg.eigh(_newey_west_hac_cov(m_mat, lags=eff_lags))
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
    n_boot: int = 1000, block_len: int | None = None, statistic: str = "Tmax", seed: int = 42,
) -> dict[str, Any]:
    """Hansen, Lunde & Nason (2011) Model Confidence Set via circular block bootstrap."""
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

    loss_mat = loss_mat[np.all(np.isfinite(loss_mat), axis=1)]
    t_len, n_models = loss_mat.shape
    if t_len < 2 or n_models < 1:
        raise ValueError(f"Need T >= 2 and M >= 1, got shape {loss_mat.shape}")
    b_len = max(int(horizon), 10) if block_len is None else max(int(block_len), 1)
    if n_models == 1:
        return {"mcs_mask": np.array([True], dtype=bool), "mcs_indices": [0], "mcs_names": names, "p_values": np.array([1.0], dtype=np.float64), "p_values_by_name": {names[0]: 1.0}, "elimination_order": [0], "alpha": float(alpha), "block_len": b_len}

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(t_len / b_len)
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    boot_idx = ((starts[:, :, None] + np.arange(b_len, dtype=np.int64)[None, None, :]) % t_len).reshape(n_boot, n_blocks * b_len)[:, :t_len]
    boot_means, sample_means = loss_mat[boot_idx].mean(axis=1), loss_mat.mean(axis=0)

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
