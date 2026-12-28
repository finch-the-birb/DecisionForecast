"""Wave D Step 4 — Deterministic v2.4.2 statistical re-aggregation.

Produces:
  1. artifacts/runs/v242_ensemble_romano_wolf_summary.json
  2. artifacts/runs/t06_v242_head_to_head_lw_tests.json

Reuses canonical statistical helpers from paper/scripts/extract_track4_numbers.py:
  - agg_stage2_group (n_boot=5000, block_len=10, seed=42, one-sided candidate-only Port-* RW,
    harmonized DSR: dsr_intra_run_n_trials, dsr_matched_n14, dsr_n_eff, n_eff_trials)
  - ledoit_wolf_sharpe_test (paired circular block bootstrap)
  - load_daily_net_returns, load_rf_daily, compute_ensemble_daily_returns
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "paper" / "scripts"))

import extract_track4_numbers as et4

RUNS = REPO_ROOT / "artifacts" / "runs"
SEEDS_5 = [42, 123, 456, 789, 2024]
SEEDS_3 = [42, 123, 456]
N_BOOT = 5000
BLOCK_LEN = 10
BOOT_SEED = 42
DSR_N_REF = 14
CORR_DSR_N_MC = 100_000
CORR_DSR_SEED = 42
MAX_WORKERS = 2

C299_TABLE2_KEYS = [
    "v241_c299_timemixer_msgca_5s",
    "v242_c299_timemixer_msgca_static_ewma090_5s",
    "v242_c299_r2_timexer_msgca_base_3s",
    "v242_c299_r2_timexer_msgca_static_ewma090_3s",
    "v242_c299_r2_timexer_msgca_t2fix_b050_3s",
    "v242_c299_r2_d1native_patchtst_msgca_base_3s",
    "v242_c299_r2_d1native_patchtst_msgca_static_ewma090_3s",
    "v242_c299_r2_d1native_patchtst_msgca_t2fix_b050_3s",
    "v241_c299_garch_x",
    "v242_c299_garch_x_static_ewma090",
    "v241_c299_caviar_as",
    "v241_c299_asym_har",
    "v241_c299_patchtst_none_5s",
    "v241_c299_patchtst_msgca_5s",
    "v242_c299_patchtst_msgca_static_ewma090_5s",
    "v241_c299_lgbm_multimodal",
    "v241_c299_lgbm_volmacro",
    "v242_c299_patchtst_msgca_nested_5s",
    "v242_c299_timemixer_msgca_nested_5s",
    "v241_c299_garch_x_nested",
]

C299_ADR025_KEYS = [
    "v241_c299_patchtst_msgca_3s",
    "v242_c299_patchtst_msgca_static_ewma090_3s",
    "v242_c299_patchtst_msgca_t2fix_b050_3s",
    "v242_c299_patchtst_msgca_t2fix_b000_3s",
    "v241_c299_patchtst_msgca_5s",
    "v242_c299_patchtst_msgca_static_ewma090_5s",
    "v241_c299_timemixer_msgca_3s",
    "v242_c299_timemixer_msgca_static_ewma090_3s",
    "v242_c299_timemixer_msgca_t2fix_b050_3s",
    "v242_c299_timemixer_msgca_t2fix_b000_3s",
    "v241_c299_timemixer_msgca_5s",
    "v242_c299_timemixer_msgca_static_ewma090_5s",
    "t06_c299_t3_3s",
    "v242_c299_t3_static_ewma090_3s",
    "v242_c299_t3_t2fix_b050_3s",
    "v242_c299_t3_t2fix_b000_3s",
    "v242_c299_r2_timexer_msgca_base_3s",
    "v242_c299_r2_timexer_msgca_static_ewma090_3s",
    "v242_c299_r2_timexer_msgca_t2fix_b050_3s",
    "v242_c299_r2_d1native_patchtst_msgca_base_3s",
    "v242_c299_r2_d1native_patchtst_msgca_static_ewma090_3s",
    "v242_c299_r2_d1native_patchtst_msgca_t2fix_b050_3s",
    "v241_c299_garch_x",
    "v242_c299_garch_x_static_ewma090",
    "v242_c299_garch_x_t2fix_b050",
    "v242_c299_garch_x_t2fix_b000",
    "v241_c299_garch_x_nested",
]

OOD53C1_24_KEYS = [
    f"v242_ood53c1_{model}_{mode}_3s"
    for model in ("patchtst_msgca", "timemixer_msgca", "patchtst_none", "t3", "t4")
    for mode in ("base", "static_ewma090", "t2fix_b050", "t2fix_b000")
] + [
    "v241_ood53c1_garch_x",
    "v242_ood53c1_garch_x_static_ewma090",
    "v242_ood53c1_garch_x_t2fix_b050",
    "v242_ood53c1_garch_x_t2fix_b000",
]


def compute_cross_family_pool(
    pool_id: str,
    group_keys: list[str],
    strat: str,
    ens_series: dict[str, dict[str, dict[str, np.ndarray]]],
    *,
    bps: str = "5bps",
    n_mc: int = CORR_DSR_N_MC,
    mc_seed: int = CORR_DSR_SEED,
) -> dict[str, Any]:
    """Compute cross-family DSR_BLdP, DSR_corr, Meucci N_eff, and joint one-sided p_RW vs LW-Cap."""
    m_trials = len(group_keys)
    assert m_trials >= 2, f"Pool {pool_id} must have >= 2 members, got {m_trials}"
    sqrt_ann = math.sqrt(float(et4.TRADING_DAYS_PER_YEAR))

    exc_map: dict[str, np.ndarray] = {}
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    sr_daily_list: list[float] = []
    for gk in group_keys:
        ret = np.asarray(ens_series[gk][strat][bps], dtype=np.float64)
        lw_ret = np.asarray(ens_series[gk]["ledoit_wolf_min_var_capped"][bps], dtype=np.float64)
        exc_map[gk] = ret
        pairs.append((gk, ret, lw_ret))
        sd = float(np.std(ret, ddof=1))
        sr_daily_list.append(float(np.mean(ret)) / sd if sd > 1e-12 else 0.0)

    s_cross_daily = float(np.std(np.asarray(sr_daily_list, dtype=np.float64), ddof=1))
    s_cross_ann = s_cross_daily * sqrt_ann

    corr_mat = et4._compute_trial_correlation_matrix(exc_map)
    assert corr_mat is not None and corr_mat.shape == (m_trials, m_trials), (
        f"Unexpected corr shape for pool {pool_id}: {None if corr_mat is None else corr_mat.shape}"
    )
    tri_idx = np.triu_indices(m_trials, k=1)
    offdiag = corr_mat[tri_idx]
    mean_offdiag = float(np.mean(offdiag))
    min_offdiag = float(np.min(offdiag))
    max_offdiag = float(np.max(offdiag))
    n_eff_meucci = float(et4.compute_effective_n_trials(exc_map))

    e_max_iid = float(et4.exact_iid_normal_max(float(m_trials)))
    e_max_corr = float(et4.exact_corr_normal_max(corr_mat, n_mc=n_mc, seed=mc_seed))
    sr0_bldp_daily = s_cross_daily * e_max_iid
    sr0_bldp_ann = sr0_bldp_daily * sqrt_ann

    rw_res = et4.romano_wolf_stepdown(
        pairs,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
        alternative="greater",
    )

    per_group: dict[str, dict[str, Any]] = {}
    sr0_corr_daily_ref: float | None = None
    for gk in group_keys:
        ret = exc_map[gk]
        finite = ret[np.isfinite(ret)]
        t_len = int(finite.size)
        sd = float(np.std(finite, ddof=1))
        sr_daily = float(np.mean(finite)) / sd if sd > 1e-12 else 0.0
        sk_raw = float(stats.skew(finite, bias=False))
        ku_raw = float(stats.kurtosis(finite, fisher=False, bias=False))
        skew = sk_raw if math.isfinite(sk_raw) else 0.0
        kurt = ku_raw if (math.isfinite(ku_raw) and ku_raw >= 1.0) else 3.0

        bldp = et4.compute_dsr_and_mintrl(
            finite,
            n_trials=float(m_trials),
            sr_trials_std_daily=s_cross_daily,
        )
        dsr_corr, sr0_corr_daily = et4.compute_correlated_null_dsr(
            sr_daily,
            n_obs=t_len,
            skew=skew,
            kurt_pearson=kurt,
            corr_matrix=corr_mat,
            n_mc=n_mc,
            seed=mc_seed,
        )
        sr0_corr_daily_ref = float(sr0_corr_daily)
        rw = rw_res[gk]
        per_group[gk] = {
            "n_obs": t_len,
            "sr_daily": sr_daily,
            "sr_ann": sr_daily * sqrt_ann,
            "skew": skew,
            "kurt_pearson": kurt,
            "dsr_cross_bldp": float(bldp["dsr"]),
            "dsr_cross_corr": float(dsr_corr),
            "sr0_bldp_daily": float(bldp["sr0_daily"]),
            "sr0_corr_daily": float(sr0_corr_daily),
            "p_rw_joint": float(rw["p_rw"]),
            "p_raw_joint": float(rw["p_raw"]),
            "t_stat_joint": float(rw["t_stat"]),
            "step_rank_joint": int(rw["step_rank"]),
        }

    assert sr0_corr_daily_ref is not None
    return {
        "pool_id": pool_id,
        "strategy": strat,
        "cost_bps": bps,
        "M": m_trials,
        "group_keys": list(group_keys),
        "s_cross_daily": s_cross_daily,
        "s_cross_ann": s_cross_ann,
        "mean_offdiag_corr": mean_offdiag,
        "min_offdiag_corr": min_offdiag,
        "max_offdiag_corr": max_offdiag,
        "n_eff_meucci": n_eff_meucci,
        "e_max_iid_bldp": e_max_iid,
        "e_max_corr": e_max_corr,
        "sr0_bldp_daily": sr0_bldp_daily,
        "sr0_bldp_ann": sr0_bldp_ann,
        "sr0_corr_daily": sr0_corr_daily_ref,
        "sr0_corr_ann": sr0_corr_daily_ref * sqrt_ann,
        "n_mc_corr": int(n_mc),
        "mc_seed_corr": int(mc_seed),
        "n_boot_rw": N_BOOT,
        "block_len_rw": BLOCK_LEN,
        "boot_seed_rw": BOOT_SEED,
        "rw_alternative": "greater",
        "rw_benchmark": "matched_ledoit_wolf_min_var_capped",
        "per_group": per_group,
    }


def _fast_pair_studentized_bootstrap(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    starts: np.ndarray,
    block_len: int,
    annualization: float = et4.TRADING_DAYS_PER_YEAR,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Algebraically identical block-sum fast path for et4._pair_studentized_bootstrap.

    Eliminates the 4D [C, K, b_len, 4] gather by precomputing the T circular block sums S[t, 4].
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', got {alternative!r}")
    one_sided = alternative == "greater"
    a_raw = np.asarray(ret_a, dtype=np.float64)
    b_raw = np.asarray(ret_b, dtype=np.float64)
    if a_raw.ndim != 1 or b_raw.ndim != 1 or a_raw.shape != b_raw.shape:
        raise ValueError(f"ret_a and ret_b must be matching 1D arrays, got {a_raw.shape} vs {b_raw.shape}")

    n_boot, n_blocks = int(starts.shape[0]), int(starts.shape[1])
    b_len = int(block_len)
    sqrt_ann = math.sqrt(float(annualization))

    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = np.ascontiguousarray(a_raw[finite], dtype=np.float64)
    b = np.ascontiguousarray(b_raw[finite], dtype=np.float64)
    t_len = int(a.size)

    def _degenerate_result(sr_a: float = 0.0, sr_b: float = 0.0) -> dict[str, Any]:
        return {
            "delta_sharpe": float(sr_a - sr_b) if (math.isfinite(sr_a) and math.isfinite(sr_b)) else 0.0,
            "sharpe_a": float(sr_a) if math.isfinite(sr_a) else 0.0,
            "sharpe_b": float(sr_b) if math.isfinite(sr_b) else 0.0,
            "t_obs": 0.0,
            "t_star": np.zeros(n_boot, dtype=np.float64),
            "se_daily": 0.0,
            "p_value": 1.0,
            "n_obs": t_len,
            "degenerate": True,
        }

    if t_len < 4:
        return _degenerate_result()

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    sr_a = sqrt_ann * (float(np.mean(a)) / std_a) if (math.isfinite(std_a) and std_a > 1e-12) else 0.0
    sr_b = sqrt_ann * (float(np.mean(b)) / std_b) if (math.isfinite(std_b) and std_b > 1e-12) else 0.0
    if not math.isfinite(std_a) or not math.isfinite(std_b) or std_a <= 1e-12 or std_b <= 1e-12:
        return _degenerate_result(sr_a, sr_b)
    if np.allclose(a, b, rtol=0.0, atol=1e-15):
        return _degenerate_result(sr_a, sr_b)

    delta_obs = float(sr_a - sr_b)
    if not math.isfinite(delta_obs) or abs(delta_obs) <= 1e-15:
        return _degenerate_result(sr_a, sr_b)

    v_mat = np.column_stack([a, b, a * a, b * b])  # [T, 4]
    nu_hat = np.mean(v_mat, axis=0)
    mu_a, mu_b, gam_a, gam_b = float(nu_hat[0]), float(nu_hat[1]), float(nu_hat[2]), float(nu_hat[3])
    var_a = gam_a - mu_a * mu_a
    var_b = gam_b - mu_b * mu_b
    if var_a <= 1e-24 or var_b <= 1e-24:
        return _degenerate_result(sr_a, sr_b)

    delta_raw = mu_a / math.sqrt(var_a) - mu_b / math.sqrt(var_b)
    if not math.isfinite(delta_raw) or abs(delta_raw) <= 1e-15:
        return _degenerate_result(sr_a, sr_b)

    va_15 = var_a**1.5
    vb_15 = var_b**1.5
    grad_f = np.array(
        [gam_a / va_15, -gam_b / vb_15, -0.5 * mu_a / va_15, 0.5 * mu_b / vb_15],
        dtype=np.float64,
    )

    lag_l = min(b_len, t_len - 1)
    g = (v_mat - nu_hat[None, :]) @ grad_f
    psi_obs = float(np.dot(g, g)) / float(t_len)
    for j in range(1, lag_l + 1):
        w_j = 1.0 - float(j) / float(lag_l + 1)
        psi_obs += 2.0 * w_j * (float(np.dot(g[j:], g[:-j])) / float(t_len))
    se_obs = math.sqrt(max(psi_obs, 0.0) / float(t_len))
    use_studentized = math.isfinite(se_obs) and se_obs > 1e-15
    stat_obs_raw = delta_raw if one_sided else abs(delta_raw)
    t_obs = float(stat_obs_raw / se_obs) if use_studentized else float(stat_obs_raw)

    # Precompute circular block sums S[t, 4] = sum_{j=0}^{b_len-1} v_mat[(t+j) % T]
    v_ext = np.concatenate([v_mat, v_mat[: b_len - 1]], axis=0)
    cs = np.zeros((v_ext.shape[0] + 1, 4), dtype=np.float64)
    np.cumsum(v_ext, axis=0, out=cs[1:])
    blk_sum_table = cs[b_len : b_len + t_len] - cs[:t_len]  # [T, 4]
    inv_b = 1.0 / float(b_len)
    inv_sqrt_b = 1.0 / math.sqrt(float(b_len))
    t_tilde = float(n_blocks * b_len)

    t_star = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start_i in range(0, n_boot, chunk):
        end_i = min(start_i + chunk, n_boot)
        bs = blk_sum_table[starts[start_i:end_i]]  # [C, K, 4]
        nu_star = np.mean(bs, axis=1) * inv_b  # [C, 4]

        mu_a_s = nu_star[:, 0]
        mu_b_s = nu_star[:, 1]
        gam_a_s = nu_star[:, 2]
        gam_b_s = nu_star[:, 3]
        var_a_s = gam_a_s - mu_a_s * mu_a_s
        var_b_s = gam_b_s - mu_b_s * mu_b_s

        safe_va_s = np.maximum(var_a_s, 1e-24)
        safe_vb_s = np.maximum(var_b_s, 1e-24)
        delta_star = mu_a_s / np.sqrt(safe_va_s) - mu_b_s / np.sqrt(safe_vb_s)
        centered_diff = (delta_star - delta_raw) if one_sided else np.abs(delta_star - delta_raw)

        if not use_studentized:
            valid_u = (var_a_s > 1e-24) & (var_b_s > 1e-24) & np.isfinite(delta_star)
            t_star[start_i:end_i] = np.where(valid_u, centered_diff, t_obs)
            continue

        va_s_15 = safe_va_s**1.5
        vb_s_15 = safe_vb_s**1.5
        grad_star = np.column_stack(
            [
                gam_a_s / va_s_15,
                -gam_b_s / vb_s_15,
                -0.5 * mu_a_s / va_s_15,
                0.5 * mu_b_s / vb_s_15,
            ]
        )
        # Note: sum(bs_k * grad) - b_len * (nu_star * grad)
        # Using bs @ grad directly avoids allocating [C, K, 4] diff array!
        s_dot_g = np.einsum("mkc,mc->mk", bs, grad_star)
        nu_dot_g = np.sum(nu_star * grad_star, axis=1) * float(b_len)
        eta_mk = (s_dot_g - nu_dot_g[:, None]) * inv_sqrt_b
        psi_star = np.mean(eta_mk * eta_mk, axis=1)
        se_star = np.sqrt(np.maximum(psi_star, 0.0) / t_tilde)

        valid_m = (var_a_s > 1e-24) & (var_b_s > 1e-24) & (se_star > 1e-15) & np.isfinite(se_star)
        t_star[start_i:end_i] = np.where(
            valid_m,
            centered_diff / np.maximum(se_star, 1e-15),
            t_obs,
        )

    exceed = int(np.sum(t_star >= t_obs - 1e-12))
    pval = float(np.clip((1 + exceed) / (n_boot + 1), 0.0, 1.0))
    return {
        "delta_sharpe": delta_obs,
        "sharpe_a": sr_a,
        "sharpe_b": sr_b,
        "t_obs": t_obs,
        "t_star": t_star,
        "se_daily": float(se_obs),
        "p_value": pval,
        "n_obs": t_len,
        "degenerate": False,
    }


def _install_fast_bootstrap() -> None:
    et4._pair_studentized_bootstrap = _fast_pair_studentized_bootstrap  # type: ignore[assignment]


def _paths(pattern: str, seeds: list[int]) -> list[str]:
    out = []
    for s in seeds:
        p = RUNS / pattern.format(s=s) / "stage2_report.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing required report: {p}")
        out.append(str(p))
    return out


def _single(dirname: str) -> list[str]:
    p = RUNS / dirname / "stage2_report.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing required report: {p}")
    return [str(p)]


def build_group_specs() -> dict[str, list[str]]:
    g: dict[str, list[str]] = {}

    # --- Survivor-299 v2.4.1 core (5-seed, matched 3-seed, Tier R1, nested) ---
    g["v241_c299_patchtst_msgca_5s"] = _paths("v241_s2_c299_patchtst_msgca_t1_rf_s{s}", SEEDS_5)
    g["v241_c299_patchtst_msgca_3s"] = _paths("v241_s2_c299_patchtst_msgca_t1_rf_s{s}", SEEDS_3)
    g["v241_c299_timemixer_msgca_5s"] = _paths("v241_s2_c299_timemixer_msgca_t1_rf_s{s}", SEEDS_5)
    g["v241_c299_timemixer_msgca_3s"] = _paths("v241_s2_c299_timemixer_msgca_t1_rf_s{s}", SEEDS_3)
    g["v241_c299_patchtst_none_5s"] = _paths("v241_s2_c299_patchtst_none_t1_rf_s{s}", SEEDS_5)
    g["v241_c299_patchtst_none_3s"] = _paths("v241_s2_c299_patchtst_none_t1_rf_s{s}", SEEDS_3)
    g["v241_c299_garch_x"] = _single("v241_s2_c299_garch_x_t1_rf")
    g["v241_c299_asym_har"] = _single("v241_s2_c299_asym_har_t1_rf")
    g["v241_c299_lgbm_volmacro"] = _single("v241_s2_c299_lgbm_volmacro_t1_rf")
    g["v241_c299_lgbm_multimodal"] = _single("v241_s2_c299_lgbm_multimodal_t1_rf")
    g["v241_c299_caviar_as"] = _single("v241_s2_c299_caviar_as_t1_rf")
    g["v241_c299_patchtst_msgca_nested_s42"] = _single("v241_s2_c299_patchtst_msgca_nested_s42")
    g["v241_c299_garch_x_nested"] = _single("v241_s2_c299_garch_x_nested")

    # --- Survivor-299 v2.4.2 5-seed nested & static EWMA(0.90) + fixed T2 (b050, b000) ---
    g["v242_c299_patchtst_msgca_nested_5s"] = _paths("v242_s2_c299_patchtst_msgca_nested_s{s}", SEEDS_5)
    g["v242_c299_timemixer_msgca_nested_5s"] = _paths("v242_s2_c299_timemixer_msgca_nested_s{s}", SEEDS_5)
    g["v242_c299_patchtst_msgca_static_ewma090_5s"] = _paths(
        "v242_s2_c299_patchtst_msgca_static_ewma090_s{s}", SEEDS_5
    )
    g["v242_c299_patchtst_msgca_static_ewma090_3s"] = _paths(
        "v242_s2_c299_patchtst_msgca_static_ewma090_s{s}", SEEDS_3
    )
    g["v242_c299_patchtst_msgca_t2fix_b050_3s"] = _paths(
        "v242_s2_c299_patchtst_msgca_t2fix_b050_s{s}", SEEDS_3
    )
    g["v242_c299_patchtst_msgca_t2fix_b000_3s"] = _paths(
        "v242_s2_c299_patchtst_msgca_t2fix_b000_s{s}", SEEDS_3
    )
    g["v242_c299_timemixer_msgca_static_ewma090_5s"] = _paths(
        "v242_s2_c299_timemixer_msgca_static_ewma090_s{s}", SEEDS_5
    )
    g["v242_c299_timemixer_msgca_static_ewma090_3s"] = _paths(
        "v242_s2_c299_timemixer_msgca_static_ewma090_s{s}", SEEDS_3
    )
    g["v242_c299_timemixer_msgca_t2fix_b050_3s"] = _paths(
        "v242_s2_c299_timemixer_msgca_t2fix_b050_s{s}", SEEDS_3
    )
    g["v242_c299_timemixer_msgca_t2fix_b000_3s"] = _paths(
        "v242_s2_c299_timemixer_msgca_t2fix_b000_s{s}", SEEDS_3
    )
    g["v242_c299_t3_static_ewma090_3s"] = _paths("v242_s2_c299_t3_static_ewma090_s{s}", SEEDS_3)
    g["v242_c299_t3_t2fix_b050_3s"] = _paths("v242_s2_c299_t3_t2fix_b050_s{s}", SEEDS_3)
    g["v242_c299_t3_t2fix_b000_3s"] = _paths("v242_s2_c299_t3_t2fix_b000_s{s}", SEEDS_3)
    g["v242_c299_garch_x_static_ewma090"] = _single("v242_s2_c299_garch_x_static_ewma090")
    g["v242_c299_garch_x_t2fix_b050"] = _single("v242_s2_c299_garch_x_t2fix_b050")
    g["v242_c299_garch_x_t2fix_b000"] = _single("v242_s2_c299_garch_x_t2fix_b000")

    # --- Tier R2 (N=299, 3-seed s42,123,456) ---
    for model in ("r2_timexer_msgca", "r2_d1native_patchtst_msgca"):
        for mode in ("base", "static_ewma090", "t2fix_b050"):
            g[f"v242_c299_{model}_{mode}_3s"] = _paths(f"v242_s2_c299_{model}_{mode}_s{{s}}", SEEDS_3)

    # --- Track 06 (v2.4.1 legacy T1-T4 on Survivor-299, kept for complete audit trail) ---
    g["t06_c299_t1_downside_es_s42"] = _single("t06_s2_c299_t1_downside_es_patchtst_msgca_s42")
    g["t06_c299_t1_blend_s42"] = _single("t06_s2_c299_t1_blend_patchtst_msgca_s42")
    g["t06_c299_t2_patchtst_msgca_3s"] = _paths("t06_s2_c299_t2_event_ewma_patchtst_msgca_s{s}", SEEDS_3)
    g["t06_c299_t2_timemixer_msgca_3s"] = _paths("t06_s2_c299_t2_event_ewma_timemixer_msgca_s{s}", SEEDS_3)
    g["t06_c299_t2_garch_x"] = _single("t06_s2_c299_t2_event_ewma_garch_x")
    g["t06_c299_t1_t2_patchtst_msgca_3s"] = _paths("t06_s2_c299_t1_t2_patchtst_msgca_s{s}", SEEDS_3)
    g["t06_c299_t1_t2_garch_x"] = _single("t06_s2_c299_t1_t2_garch_x")
    g["t06_c299_t3_3s"] = _paths("t06_s2_c299_t3_s{s}", SEEDS_3)
    g["t06_c299_t4_3s"] = _paths("t06_s2_c299_t4_s{s}", SEEDS_3)
    g["t06_c299_t2_t3_3s"] = _paths("t06_s2_c299_t2_t3_s{s}", SEEDS_3)
    g["t06_c299_t2_t4_3s"] = _paths("t06_s2_c299_t2_t4_s{s}", SEEDS_3)
    g["t06_c299_t1_t2_t3_s42"] = _single("t06_s2_c299_t1_t2_t3_s42")
    g["t06_c299_t1_t2_t4_s42"] = _single("t06_s2_c299_t1_t2_t4_s42")

    # --- 3-seed OOD 5.3C-1 (63 v242_s2_ood53c1_* + v241_s2_ood53c1_garch_x_t1_rf = 64 runs) ---
    for model in ("patchtst_msgca", "timemixer_msgca", "patchtst_none", "t3", "t4"):
        for mode in ("base", "static_ewma090", "t2fix_b050", "t2fix_b000"):
            g[f"v242_ood53c1_{model}_{mode}_3s"] = _paths(f"v242_s2_ood53c1_{model}_{mode}_s{{s}}", SEEDS_3)
    g["v241_ood53c1_garch_x"] = _single("v241_s2_ood53c1_garch_x_t1_rf")
    g["v242_ood53c1_garch_x_static_ewma090"] = _single("v242_s2_ood53c1_garch_x_static_ewma090")
    g["v242_ood53c1_garch_x_t2fix_b050"] = _single("v242_s2_ood53c1_garch_x_t2fix_b050")
    g["v242_ood53c1_garch_x_t2fix_b000"] = _single("v242_s2_ood53c1_garch_x_t2fix_b000")

    # --- PIT-300 ---
    g["v241_pit300_patchtst_msgca_s42"] = _single("v241_s2_pit300_patchtst_msgca_t1_rf_s42")
    g["v241_pit300_garch_x"] = _single("v241_s2_pit300_garch_x_t1_rf")

    # --- Legacy v2.4.1 OOD 5.3C-1 s42 (kept for audit trail) ---
    g["t06_ood53c1_t1_downside_es_s42"] = _single("t06_s2_ood53c1_t1_downside_es_patchtst_msgca_s42")
    g["t06_ood53c1_t2_patchtst_msgca_s42"] = _single("t06_s2_ood53c1_t2_event_ewma_patchtst_msgca_s42")
    g["t06_ood53c1_t2_timemixer_msgca_s42"] = _single("t06_s2_ood53c1_t2_event_ewma_timemixer_msgca_s42")
    g["t06_ood53c1_t2_garch_x"] = _single("t06_s2_ood53c1_t2_event_ewma_garch_x")
    g["t06_ood53c1_t1_t2_patchtst_msgca_s42"] = _single("t06_s2_ood53c1_t1_t2_patchtst_msgca_s42")
    g["t06_ood53c1_t3_s42"] = _single("t06_s2_ood53c1_t3_s42")
    g["t06_ood53c1_t4_s42"] = _single("t06_s2_ood53c1_t4_s42")
    g["t06_ood53c1_t2_t3_s42"] = _single("t06_s2_ood53c1_t2_t3_s42")
    g["t06_ood53c1_t2_t4_s42"] = _single("t06_s2_ood53c1_t2_t4_s42")

    return g


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    return obj


def _pair_test_both(ret_a: np.ndarray, ret_b: np.ndarray) -> dict[str, Any]:
    res_2s = et4.ledoit_wolf_sharpe_test(
        ret_a,
        ret_b,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
        alternative="two-sided",
    )
    res_gt = et4.ledoit_wolf_sharpe_test(
        ret_a,
        ret_b,
        block_len=BLOCK_LEN,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
        alternative="greater",
    )
    return {
        "delta_sharpe": float(res_2s["delta_sharpe"]),
        "sharpe_a": float(res_2s["sharpe_a"]),
        "sharpe_b": float(res_2s["sharpe_b"]),
        "t_stat": float(res_2s["t_stat"]),
        "p_two_sided": float(res_2s["p_value"]),
        "p_greater": float(res_gt["p_value"]),
        "rho": float(res_2s["rho"]),
        "mdes_ann": float(res_2s["mdes_ann"]),
        "n_obs": int(res_2s["n_obs"]),
        "n_boot": int(res_2s["n_boot"]),
        "block_len": int(res_2s["block_len"]),
    }


def _to_delta_pct(val: float, ref: float) -> float | None:
    if ref == 0.0 or not math.isfinite(val) or not math.isfinite(ref):
        return None
    return float((val - ref) / ref * 100.0)


def _extract_s2_compact(group_data: dict[str, Any], strat: str, bps: str = "5bps") -> dict[str, Any] | None:
    ports = group_data.get("portfolios", {})
    if strat not in ports or bps not in ports[strat]:
        return None
    d = ports[strat][bps]
    lw_info = d.get("lw_pval_vs_lw_minvar_capped") or {}
    return {
        "net_sharpe_mean": d["net_sharpe"]["mean"],
        "net_sharpe_std": d["net_sharpe"]["std"],
        "net_sharpe_min": d["net_sharpe"]["min"],
        "net_sharpe_max": d["net_sharpe"]["max"],
        "ensemble_sharpe": d.get("ensemble_sharpe"),
        "avg_one_way_turnover_mean": d["avg_one_way_turnover"]["mean"],
        "avg_one_way_turnover_std": d["avg_one_way_turnover"]["std"],
        "max_drawdown_mean": d["max_drawdown"]["mean"],
        "cvar_5pct_mean": d["cvar_5pct"]["mean"],
        "dsr_intra_run": d.get("dsr_intra_run_n_trials"),
        "dsr_matched_n14": d.get("dsr_matched_n14"),
        "dsr_n_eff": d.get("dsr_n_eff"),
        "dsr_corr_intra": d.get("dsr_corr_intra"),
        "n_eff_trials": d.get("n_eff_trials"),
        "dsr_cross_bldp": d.get("dsr_cross_bldp"),
        "dsr_cross_corr": d.get("dsr_cross_corr"),
        "p_rw_joint": d.get("p_rw_joint"),
        "p_raw_joint": d.get("p_raw_joint"),
        "cross_family_pool_id": d.get("cross_family_pool_id"),
        "cross_family_m_trials": d.get("cross_family_m_trials"),
        "dsr_cross_bldp_m27": d.get("dsr_cross_bldp_m27"),
        "dsr_cross_corr_m27": d.get("dsr_cross_corr_m27"),
        "p_rw_joint_m27": d.get("p_rw_joint_m27"),
        "p_rw_vs_lw_cap": lw_info.get("p_rw"),
        "p_raw_vs_lw_cap": lw_info.get("p_raw"),
    }


def _agg_worker(args: tuple[str, list[str]]) -> tuple[str, dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    _install_fast_bootstrap()
    gname, paths = args
    gdata, gseries = et4.agg_stage2_group(
        paths,
        n_boot=N_BOOT,
        block_len=BLOCK_LEN,
        seed=BOOT_SEED,
        dsr_n_trials_ref=DSR_N_REF,
        return_ensemble_series=True,
    )
    return gname, gdata, gseries


def main() -> None:
    _install_fast_bootstrap()
    t0 = time.time()
    specs = build_group_specs()
    # Assert exact 64 OOD runs coverage (63 v242_s2_ood53c1_* + v241_s2_ood53c1_garch_x_t1_rf)
    ood_dirs = sorted(
        {
            Path(p).parent.name
            for k, paths in specs.items()
            if (k.startswith("v242_ood53c1_") or k == "v241_ood53c1_garch_x")
            for p in paths
        }
    )
    assert len(ood_dirs) == 64, f"Expected 64 OOD 5.3C-1 runs, got {len(ood_dirs)}"
    v242_ood_count = sum(1 for d in ood_dirs if d.startswith("v242_s2_ood53c1_"))
    assert v242_ood_count == 63, f"Expected 63 v242_s2_ood53c1_* runs, got {v242_ood_count}"

    summary_groups: dict[str, Any] = {}
    ens_series: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    n_workers = min(MAX_WORKERS, max(1, (os.cpu_count() or 2)))
    print(
        f"Aggregating {len(specs)} Stage 2 groups across {n_workers} workers "
        f"(n_boot={N_BOOT}, block_len={BLOCK_LEN}, seed={BOOT_SEED})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_agg_worker, (gname, paths)) for gname, paths in specs.items()]
        for done_cnt, fut in enumerate(as_completed(futs), 1):
            gname, gdata, gseries = fut.result()
            summary_groups[gname] = gdata
            ens_series[gname] = gseries
            if done_cnt % 15 == 0 or done_cnt == len(specs):
                print(f"  [{done_cnt}/{len(specs)}] {gname} ({time.time() - t0:.1f}s)", flush=True)

    # Restore deterministic key order matching build_group_specs()
    summary_groups = {k: summary_groups[k] for k in specs}
    ens_series = {k: ens_series[k] for k in specs}

    # --- Cross-family statistical post-aggregation (DSR_BLdP, DSR_corr, Joint p_RW) ---
    assert len(C299_TABLE2_KEYS) == 20 and len(set(C299_TABLE2_KEYS)) == 20
    assert len(C299_ADR025_KEYS) == 27 and len(set(C299_ADR025_KEYS)) == 27
    assert len(OOD53C1_24_KEYS) == 24 and len(set(OOD53C1_24_KEYS)) == 24

    cross_family_pools: dict[str, dict[str, Any]] = {}
    pool_specs = [
        ("c299_table2_p3", C299_TABLE2_KEYS, "Port-3"),
        ("c299_table2_p4", C299_TABLE2_KEYS, "Port-4"),
        ("c299_adr025_p3", C299_ADR025_KEYS, "Port-3"),
        ("c299_adr025_p4", C299_ADR025_KEYS, "Port-4"),
        ("ood53c1_24_p3", OOD53C1_24_KEYS, "Port-3"),
        ("ood53c1_24_p4", OOD53C1_24_KEYS, "Port-4"),
    ]
    print(f"Computing {len(pool_specs)} cross-family pools...", flush=True)
    for pid, gkeys, strat in pool_specs:
        pres = compute_cross_family_pool(pid, gkeys, strat, ens_series)
        cross_family_pools[pid] = pres
        print(
            f"  {pid}: M={pres['M']}, s_cross_ann={pres['s_cross_ann']:.4f}, "
            f"mean_r={pres['mean_offdiag_corr']:.4f}, n_eff={pres['n_eff_meucci']:.3f}, "
            f"sr0_bldp_ann={pres['sr0_bldp_ann']:.4f}, sr0_corr_ann={pres['sr0_corr_ann']:.4f}",
            flush=True,
        )

    # Attach pool metrics to group records (primary: M=20 for ADR-024 Table 2, M=27 for ADR-025-only, M=24 for OOD)
    # Plus explicit *_m27 keys on every member of C299_ADR025_KEYS so ADR-025 Table 2 uses a uniform M=27 pool.
    for pid in ("c299_adr025_p3", "c299_adr025_p4"):
        pres = cross_family_pools[pid]
        strat = pres["strategy"]
        for gk, info in pres["per_group"].items():
            rec = summary_groups[gk]["portfolios"][strat]["5bps"]
            rec["dsr_cross_bldp_m27"] = info["dsr_cross_bldp"]
            rec["dsr_cross_corr_m27"] = info["dsr_cross_corr"]
            rec["p_rw_joint_m27"] = info["p_rw_joint"]
            rec["p_raw_joint_m27"] = info["p_raw_joint"]
            rec["cross_family_n_eff_meucci_m27"] = pres["n_eff_meucci"]
            # Default keys populated here; c299_table2_* overwrites for the 20 core ADR-024 rows below.
            rec["dsr_cross_bldp"] = info["dsr_cross_bldp"]
            rec["dsr_cross_corr"] = info["dsr_cross_corr"]
            rec["p_rw_joint"] = info["p_rw_joint"]
            rec["p_raw_joint"] = info["p_raw_joint"]
            rec["t_stat_joint"] = info["t_stat_joint"]
            rec["cross_family_pool_id"] = pid
            rec["cross_family_m_trials"] = pres["M"]
            rec["cross_family_n_eff_meucci"] = pres["n_eff_meucci"]

    for pid in ("c299_table2_p3", "c299_table2_p4", "ood53c1_24_p3", "ood53c1_24_p4"):
        pres = cross_family_pools[pid]
        strat = pres["strategy"]
        for gk, info in pres["per_group"].items():
            rec = summary_groups[gk]["portfolios"][strat]["5bps"]
            rec["dsr_cross_bldp"] = info["dsr_cross_bldp"]
            rec["dsr_cross_corr"] = info["dsr_cross_corr"]
            rec["p_rw_joint"] = info["p_rw_joint"]
            rec["p_raw_joint"] = info["p_raw_joint"]
            rec["t_stat_joint"] = info["t_stat_joint"]
            rec["cross_family_pool_id"] = pid
            rec["cross_family_m_trials"] = pres["M"]
            rec["cross_family_n_eff_meucci"] = pres["n_eff_meucci"]

    out_summary_path = RUNS / "v242_ensemble_romano_wolf_summary.json"
    out_summary = {
        "schema_version": "v2.4.2-wave-d",
        "generated_by": "paper/scripts/aggregate_v242_wave_d.py",
        "params": {
            "n_boot": N_BOOT,
            "block_len": BLOCK_LEN,
            "boot_seed": BOOT_SEED,
            "dsr_n_trials_ref": DSR_N_REF,
            "corr_dsr_n_mc": CORR_DSR_N_MC,
            "corr_dsr_seed": CORR_DSR_SEED,
            "primary_rw_alternative": "greater",
            "primary_rw_family": "port_candidates_only",
            "max_workers": n_workers,
            "ood_runs_covered": len(ood_dirs),
            "ood_v242_runs_covered": v242_ood_count,
            "ood_garchx_base_run": "v241_s2_ood53c1_garch_x_t1_rf",
        },
        "cross_family_pools": _json_clean(cross_family_pools),
        "groups": _json_clean(summary_groups),
    }
    out_summary_path.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_summary_path} ({len(summary_groups)} groups, {len(cross_family_pools)} cross-family pools)", flush=True)

    # --- Build t06_v242_head_to_head_lw_tests.json ---
    def _build_entry(
        label: str,
        group_key: str,
        base_key: str,
        lw_key: str | None = None,
    ) -> dict[str, Any]:
        lw_src = lw_key or base_key
        gd = summary_groups[group_key]
        bd = summary_groups[base_key]
        item: dict[str, Any] = {
            "group_key": group_key,
            "base_key": base_key,
            "n_seeds": gd["n_seeds"],
            "run_ids": gd["run_ids"],
            "portfolios": {},
            "vs_base": {},
            "vs_lw_cap": {},
        }
        for strat in ("Port-3", "Port-4"):
            p5 = _extract_s2_compact(gd, strat, "5bps")
            p10 = _extract_s2_compact(gd, strat, "10bps")
            b5 = _extract_s2_compact(bd, strat, "5bps")
            if p5 is None or b5 is None:
                continue
            p5["to_delta_pct_vs_base"] = _to_delta_pct(
                p5["avg_one_way_turnover_mean"], b5["avg_one_way_turnover_mean"]
            )
            p5["sr_delta_mean_vs_base"] = float(p5["net_sharpe_mean"] - b5["net_sharpe_mean"])
            item["portfolios"][strat] = {"5bps": p5, "10bps": p10}
            if strat in ens_series[group_key] and strat in ens_series[base_key]:
                if group_key == base_key:
                    item["vs_base"][strat] = {"5bps": None, "note": "self_reference"}
                else:
                    item["vs_base"][strat] = {
                        "5bps": _pair_test_both(
                            ens_series[group_key][strat]["5bps"],
                            ens_series[base_key][strat]["5bps"],
                        ),
                        "10bps": _pair_test_both(
                            ens_series[group_key][strat]["10bps"],
                            ens_series[base_key][strat]["10bps"],
                        ),
                    }
            lw_strat = "ledoit_wolf_min_var_capped"
            if strat in ens_series[group_key] and lw_strat in ens_series[lw_src]:
                item["vs_lw_cap"][strat] = {
                    "5bps": _pair_test_both(
                        ens_series[group_key][strat]["5bps"],
                        ens_series[lw_src][lw_strat]["5bps"],
                    ),
                    "10bps": _pair_test_both(
                        ens_series[group_key][strat]["10bps"],
                        ens_series[lw_src][lw_strat]["10bps"],
                    ),
                }
        return item

    # Survivor-299 4-way matrix + Tier R2 + T3/T4/legacy T2
    c299_matrix: dict[str, dict[str, Any]] = {}
    c299_specs: list[tuple[str, str, str, str]] = [
        # (family, mode, group_key, base_key)
        ("patchtst_msgca_5s", "base", "v241_c299_patchtst_msgca_5s", "v241_c299_patchtst_msgca_5s"),
        ("patchtst_msgca_5s", "static_ewma090", "v242_c299_patchtst_msgca_static_ewma090_5s", "v241_c299_patchtst_msgca_5s"),
        ("patchtst_msgca_5s", "nested", "v242_c299_patchtst_msgca_nested_5s", "v241_c299_patchtst_msgca_5s"),
        ("patchtst_msgca_3s", "base", "v241_c299_patchtst_msgca_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "static_ewma090", "v242_c299_patchtst_msgca_static_ewma090_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t2fix_b050", "v242_c299_patchtst_msgca_t2fix_b050_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t2fix_b000", "v242_c299_patchtst_msgca_t2fix_b000_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t2_v241_d015", "t06_c299_t2_patchtst_msgca_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t1_t2_v241", "t06_c299_t1_t2_patchtst_msgca_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t4_base", "t06_c299_t4_3s", "v241_c299_patchtst_msgca_3s"),
        ("patchtst_msgca_3s", "t2_t4_v241", "t06_c299_t2_t4_3s", "v241_c299_patchtst_msgca_3s"),
        ("timemixer_msgca_5s", "base", "v241_c299_timemixer_msgca_5s", "v241_c299_timemixer_msgca_5s"),
        ("timemixer_msgca_5s", "static_ewma090", "v242_c299_timemixer_msgca_static_ewma090_5s", "v241_c299_timemixer_msgca_5s"),
        ("timemixer_msgca_5s", "nested", "v242_c299_timemixer_msgca_nested_5s", "v241_c299_timemixer_msgca_5s"),
        ("timemixer_msgca_3s", "base", "v241_c299_timemixer_msgca_3s", "v241_c299_timemixer_msgca_3s"),
        ("timemixer_msgca_3s", "static_ewma090", "v242_c299_timemixer_msgca_static_ewma090_3s", "v241_c299_timemixer_msgca_3s"),
        ("timemixer_msgca_3s", "t2fix_b050", "v242_c299_timemixer_msgca_t2fix_b050_3s", "v241_c299_timemixer_msgca_3s"),
        ("timemixer_msgca_3s", "t2fix_b000", "v242_c299_timemixer_msgca_t2fix_b000_3s", "v241_c299_timemixer_msgca_3s"),
        ("timemixer_msgca_3s", "t2_v241_d015", "t06_c299_t2_timemixer_msgca_3s", "v241_c299_timemixer_msgca_3s"),
        ("t3_msgca_surprise_3s", "base", "t06_c299_t3_3s", "t06_c299_t3_3s"),
        ("t3_msgca_surprise_3s", "static_ewma090", "v242_c299_t3_static_ewma090_3s", "t06_c299_t3_3s"),
        ("t3_msgca_surprise_3s", "t2fix_b050", "v242_c299_t3_t2fix_b050_3s", "t06_c299_t3_3s"),
        ("t3_msgca_surprise_3s", "t2fix_b000", "v242_c299_t3_t2fix_b000_3s", "t06_c299_t3_3s"),
        ("t3_msgca_surprise_3s", "t2_v241_d015", "t06_c299_t2_t3_3s", "t06_c299_t3_3s"),
        ("r2_timexer_msgca_3s", "base", "v242_c299_r2_timexer_msgca_base_3s", "v242_c299_r2_timexer_msgca_base_3s"),
        ("r2_timexer_msgca_3s", "static_ewma090", "v242_c299_r2_timexer_msgca_static_ewma090_3s", "v242_c299_r2_timexer_msgca_base_3s"),
        ("r2_timexer_msgca_3s", "t2fix_b050", "v242_c299_r2_timexer_msgca_t2fix_b050_3s", "v242_c299_r2_timexer_msgca_base_3s"),
        ("r2_d1native_patchtst_msgca_3s", "base", "v242_c299_r2_d1native_patchtst_msgca_base_3s", "v242_c299_r2_d1native_patchtst_msgca_base_3s"),
        ("r2_d1native_patchtst_msgca_3s", "static_ewma090", "v242_c299_r2_d1native_patchtst_msgca_static_ewma090_3s", "v242_c299_r2_d1native_patchtst_msgca_base_3s"),
        ("r2_d1native_patchtst_msgca_3s", "t2fix_b050", "v242_c299_r2_d1native_patchtst_msgca_t2fix_b050_3s", "v242_c299_r2_d1native_patchtst_msgca_base_3s"),
        ("garch_x", "base", "v241_c299_garch_x", "v241_c299_garch_x"),
        ("garch_x", "static_ewma090", "v242_c299_garch_x_static_ewma090", "v241_c299_garch_x"),
        ("garch_x", "t2fix_b050", "v242_c299_garch_x_t2fix_b050", "v241_c299_garch_x"),
        ("garch_x", "t2fix_b000", "v242_c299_garch_x_t2fix_b000", "v241_c299_garch_x"),
        ("garch_x", "nested", "v241_c299_garch_x_nested", "v241_c299_garch_x"),
        ("garch_x", "t2_v241_d015", "t06_c299_t2_garch_x", "v241_c299_garch_x"),
    ]
    for fam, mode, gkey, bkey in c299_specs:
        c299_matrix.setdefault(fam, {})[mode] = _build_entry(f"c299_{fam}_{mode}", gkey, bkey)

    # Extra matched comparisons vs PatchTST+MSGCA 3-seed base for T3/T4
    extra_tests: dict[str, Any] = {}
    for label, gkey, bkey, strat in [
        ("c299_t3_base_vs_patchtst_base_3s_P3", "t06_c299_t3_3s", "v241_c299_patchtst_msgca_3s", "Port-3"),
        ("c299_t3_ewma090_vs_patchtst_ewma090_3s_P3", "v242_c299_t3_static_ewma090_3s", "v242_c299_patchtst_msgca_static_ewma090_3s", "Port-3"),
        ("c299_t3_t2fix_b050_vs_patchtst_base_3s_P3", "v242_c299_t3_t2fix_b050_3s", "v241_c299_patchtst_msgca_3s", "Port-3"),
        ("c299_t4_base_vs_patchtst_base_3s_P3", "t06_c299_t4_3s", "v241_c299_patchtst_msgca_3s", "Port-3"),
        ("c299_t3_base_vs_patchtst_base_3s_P4", "t06_c299_t3_3s", "v241_c299_patchtst_msgca_3s", "Port-4"),
        ("c299_t3_ewma090_vs_patchtst_ewma090_3s_P4", "v242_c299_t3_static_ewma090_3s", "v242_c299_patchtst_msgca_static_ewma090_3s", "Port-4"),
        ("c299_r2_timexer_ewma090_vs_lwcap_P3", "v242_c299_r2_timexer_msgca_static_ewma090_3s", "v242_c299_r2_timexer_msgca_static_ewma090_3s", "Port-3"),
        ("c299_patchtst_t2fix_b050_vs_ewma090_3s_P3", "v242_c299_patchtst_msgca_t2fix_b050_3s", "v242_c299_patchtst_msgca_static_ewma090_3s", "Port-3"),
        ("c299_timemixer_t2fix_b050_vs_ewma090_3s_P3", "v242_c299_timemixer_msgca_t2fix_b050_3s", "v242_c299_timemixer_msgca_static_ewma090_3s", "Port-3"),
        ("c299_t3_t2fix_b050_vs_ewma090_3s_P3", "v242_c299_t3_t2fix_b050_3s", "v242_c299_t3_static_ewma090_3s", "Port-3"),
        ("c299_garchx_t2fix_b050_vs_ewma090_P3", "v242_c299_garch_x_t2fix_b050", "v242_c299_garch_x_static_ewma090", "Port-3"),
        ("c299_r2_timexer_t2fix_b050_vs_ewma090_3s_P3", "v242_c299_r2_timexer_msgca_t2fix_b050_3s", "v242_c299_r2_timexer_msgca_static_ewma090_3s", "Port-3"),
        ("ood_t3_ewma090_vs_patchtst_ewma090_3s_P3", "v242_ood53c1_t3_static_ewma090_3s", "v242_ood53c1_patchtst_msgca_static_ewma090_3s", "Port-3"),
        ("ood_t3_ewma090_vs_patchtst_ewma090_3s_P4", "v242_ood53c1_t3_static_ewma090_3s", "v242_ood53c1_patchtst_msgca_static_ewma090_3s", "Port-4"),
        ("ood_timemixer_ewma090_vs_garchx_ewma090_3s_P4", "v242_ood53c1_timemixer_msgca_static_ewma090_3s", "v242_ood53c1_garch_x_static_ewma090", "Port-4"),
        ("ood_timemixer_ewma090_vs_garchx_base_3s_P4", "v242_ood53c1_timemixer_msgca_static_ewma090_3s", "v241_ood53c1_garch_x", "Port-4"),
        ("ood_t3_ewma090_vs_lwcap_3s_P4", "v242_ood53c1_t3_static_ewma090_3s", "v242_ood53c1_t3_static_ewma090_3s", "Port-4"),
        ("ood_timemixer_ewma090_vs_lwcap_3s_P4", "v242_ood53c1_timemixer_msgca_static_ewma090_3s", "v242_ood53c1_timemixer_msgca_static_ewma090_3s", "Port-4"),
    ]:
        if "lwcap" in label:
            extra_tests[label] = _pair_test_both(
                ens_series[gkey][strat]["5bps"],
                ens_series[bkey]["ledoit_wolf_min_var_capped"]["5bps"],
            )
        else:
            extra_tests[label] = _pair_test_both(
                ens_series[gkey][strat]["5bps"],
                ens_series[bkey][strat]["5bps"],
            )

    # 3-seed OOD 5.3C-1 4-way matrix (all 5 neural models x 3 seeds + garch_x)
    ood_matrix: dict[str, dict[str, Any]] = {}
    for model in ("patchtst_msgca", "timemixer_msgca", "patchtst_none", "t3", "t4"):
        base_key = f"v242_ood53c1_{model}_base_3s"
        for mode in ("base", "static_ewma090", "t2fix_b050", "t2fix_b000"):
            gkey = f"v242_ood53c1_{model}_{mode}_3s"
            ood_matrix.setdefault(f"{model}_3s", {})[mode] = _build_entry(
                f"ood_{model}_{mode}", gkey, base_key
            )
    for mode, gkey in [
        ("base", "v241_ood53c1_garch_x"),
        ("static_ewma090", "v242_ood53c1_garch_x_static_ewma090"),
        ("t2fix_b050", "v242_ood53c1_garch_x_t2fix_b050"),
        ("t2fix_b000", "v242_ood53c1_garch_x_t2fix_b000"),
    ]:
        ood_matrix.setdefault("garch_x", {})[mode] = _build_entry(
            f"ood_garch_x_{mode}", gkey, "v241_ood53c1_garch_x"
        )

    out_h2h_path = RUNS / "t06_v242_head_to_head_lw_tests.json"
    out_h2h = {
        "schema_version": "v2.4.2-wave-d",
        "generated_by": "paper/scripts/aggregate_v242_wave_d.py",
        "params": {
            "n_boot": N_BOOT,
            "block_len": BLOCK_LEN,
            "boot_seed": BOOT_SEED,
            "dsr_n_trials_ref": DSR_N_REF,
            "to_delta_pct_note": "Computed from unrounded matched-seed mean turnover floats before rounding.",
        },
        "survivor_299": _json_clean(c299_matrix),
        "ood_53c1_3seed": _json_clean(ood_matrix),
        "extra_paired_tests": _json_clean(extra_tests),
    }
    out_h2h_path.write_text(json.dumps(out_h2h, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_h2h_path} ({time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
