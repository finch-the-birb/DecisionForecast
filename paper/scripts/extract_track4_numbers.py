"""Programmatic Single-Source-of-Truth Extractor for Track 4 (Диплом_v3 / VAK / TMLR).

Reads ONLY frozen verified JSON artifacts on main @ 52f9fa1 (v2.2-openreview-verified):
- artifacts/runs/level3_dataset_stats/stats.json
- artifacts/runs/stage1_oos_level3_canonical11_s{42,123,456}/oos_report.json + canonical5_s{789,2024} (uniform 11-model 5-seed)
- artifacts/runs/stage1_oos_level3_canonical_s{42,123,456}/oos_report.json (20-model 3-seed ablations)
- artifacts/runs/stage1_oos_s416_ablation_c300_s42/oos_report.json (CI vs channel-mixing screening)
- artifacts/runs/stage1_oos_level3_c100_canonical_s*/oos_report.json (3-seed N=100)
- artifacts/runs/stage1_oos_level3_pool_l*/oos_report.json
- artifacts/runs/stage2_v22_*/stage2_report.json (36 v2.2 OpenReview runs)
- Selected v2.0/v2.1 sensitivity runs (EWMA 0.0/0.75/0.94, joint_radius, scale_sigmah)

Writes strictly local files under paper/diplom_v3_ru/:
- evidence_pack.json
- evidence_tables.md
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from scipy import special, stats

SEEDS_5 = [42, 123, 456, 789, 2024]
SEEDS_3 = [42, 123, 456]

TRADING_DAYS_PER_YEAR: float = 252.0
SQRT_252: float = math.sqrt(TRADING_DAYS_PER_YEAR)
DEFAULT_N_BOOT: int = 5000
DEFAULT_BLOCK_LEN: int = 10
DEFAULT_BOOT_SEED: int = 42
DEFAULT_DSR_N_TRIALS_REF: int = 14
_BOOT_CHUNK_SIZE: int = 500

BENCHMARK_KEY_SUFFIX: dict[str, str] = {
    "equal_weight_1_n": "ew",
    "ledoit_wolf_min_var": "lw_minvar",
    "ledoit_wolf_min_var_capped": "lw_minvar_capped",
}
BENCHMARK_STRATEGIES: tuple[str, ...] = tuple(BENCHMARK_KEY_SUFFIX.keys())

_RETURN_KEY_RE = re.compile(r"^(.*?)(?:__|@|::|_)(\d+(?:\.\d+)?)bps$")
_IGNORED_NPZ_KEYS: frozenset[str] = frozenset(
    {
        "dates",
        "timestamps",
        "fold_boundaries",
        "tickers",
        "strategy_names",
        "strategy_keys",
        "cost_bps_grid",
        "metadata",
        "rf_daily",
        "n_days",
    }
)
_PAIRED_CONTROL_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "port3_lora_vs_port3",
        ("Port-3+LoRA", "Port-3_lora_cal4", "Port-3_LoRA", "Port-3_lora"),
        ("Port-3",),
    ),
    ("port5_vs_port4", ("Port-5",), ("Port-4",)),
)
_CROSS_GROUP_NEURAL_LORA_STRATS: tuple[str, ...] = (
    "Port-3+LoRA",
    "Port-3_lora_cal4",
    "Port-3_LoRA",
    "Port-3_lora",
    "Port-5",
)


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    ddof = 1 if len(arr) > 1 else 0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": len(arr),
    }


def extract_stage1() -> dict[str, Any]:
    # Uniform 11-model 5-seed benchmark (fixes B-3 mixed 20/11-model MCS/Holm pool)
    s1_paths_5_uniform = {
        42: "artifacts/runs/stage1_oos_level3_canonical11_s42/oos_report.json",
        123: "artifacts/runs/stage1_oos_level3_canonical11_s123/oos_report.json",
        456: "artifacts/runs/stage1_oos_level3_canonical11_s456/oos_report.json",
        789: "artifacts/runs/stage1_oos_level3_canonical5_s789/oos_report.json",
        2024: "artifacts/runs/stage1_oos_level3_canonical5_s2024/oos_report.json",
    }
    # Full 20-model 3-seed ablation matrix
    s1_paths_3_full20 = {
        42: "artifacts/runs/stage1_oos_level3_canonical_s42/oos_report.json",
        123: "artifacts/runs/stage1_oos_level3_canonical_s123/oos_report.json",
        456: "artifacts/runs/stage1_oos_level3_canonical_s456/oos_report.json",
    }
    reports_5 = {s: load_json(p) for s, p in s1_paths_5_uniform.items()}
    reports_3 = {s: load_json(p) for s, p in s1_paths_3_full20.items()}

    models_5 = sorted(set.intersection(*(set(r["models"].keys()) for r in reports_5.values())))
    models_3 = sorted(set.intersection(*(set(r["models"].keys()) for r in reports_3.values())))
    assert len(models_5) == 11, f"Expected 11 uniform models, got {len(models_5)}"
    assert len(models_3) == 20, f"Expected 20 full models, got {len(models_3)}"

    metrics = [
        "cal_crps", "cal_wql", "cal_winkler", "cal_fz0", "cal_coverage", "cal_mpiw",
        "raw_crps", "raw_wql", "raw_winkler", "raw_fz0", "raw_coverage", "raw_mpiw",
        "cal_crps_h1", "cal_winkler_h1", "cal_fz0_h1", "cal_coverage_h1",
        "cal_crps_h5", "cal_winkler_h5", "cal_fz0_h5",
        "cal_crps_h10", "cal_winkler_h10", "cal_fz0_h10",
        "left_dq_oos_pass_rate_h1", "left_lr_uc_pass_rate", "left_lr_cc_pass_rate",
        "left_z2_pass_rate", "left_z2_pass_rate_h1", "left_z2_mean",
        "cal_fz0_clipped_rate", "raw_fz0_clipped_rate",
    ]

    def agg_models(reports: dict[int, dict[str, Any]], seeds: list[int], model_list: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in model_list:
            entry: dict[str, Any] = {}
            for k in metrics:
                vals = [reports[s]["models"][m][k] for s in seeds if k in reports[s]["models"][m]]
                if vals:
                    entry[k] = ms(vals)
            cal_mcs, raw_mcs, h1_fz0_mcs = [], [], []
            for s in seeds:
                r = reports[s]
                c_cnt = sum(
                    1
                    for h in ("h1", "h5", "h10")
                    for met in ("crps", "wql", "winkler", "fz0")
                    if m in r["mcs"][h][met]["mcs_names"]
                )
                r_cnt = sum(
                    1
                    for h in ("h1", "h5", "h10")
                    for met in ("crps", "wql", "winkler", "fz0")
                    if m in r["mcs_raw"][h][met]["mcs_names"]
                )
                cal_mcs.append(c_cnt)
                raw_mcs.append(r_cnt)
                h1_fz0_mcs.append(1 if m in r["mcs"]["h1"]["fz0"]["mcs_names"] else 0)
            entry["cal_mcs_12"] = ms(cal_mcs)
            entry["raw_mcs_12"] = ms(raw_mcs)
            entry["h1_fz0_mcs_hits"] = int(sum(h1_fz0_mcs))
            entry["n_seeds"] = len(seeds)

            if all(m in reports[s].get("basel_traffic_light", {}) for s in seeds):
                b_keys = [
                    "green_zone_share", "amber_zone_share", "red_zone_share",
                    "mean_multiplier_k", "mean_implied_capital_var", "mean_stressed_es_250bp",
                ]
                entry["basel"] = {
                    bk: ms([reports[s]["basel_traffic_light"][m][bk] for s in seeds])
                    for bk in b_keys
                }

            if all(m in reports[s].get("per_fold", {}) for s in seeds):
                pf: dict[str, Any] = {}
                for fold_k in ("fold_1_2021", "fold_2_2022", "fold_3_2023"):
                    pf[fold_k] = {
                        fk: ms([reports[s]["per_fold"][m][fold_k][fk] for s in seeds])
                        for fk in ("cal_crps", "cal_winkler", "cal_fz0", "cal_coverage", "dq_h1_pass_rate")
                    }
                entry["per_fold"] = pf
            out[m] = entry
        return out

    def agg_pairwise(reports: dict[int, dict[str, Any]], seeds: list[int], ref_model: str) -> dict[str, Any]:
        res: dict[str, Any] = {}
        comps = sorted(
            set.intersection(
                *(set(reports[s]["pairwise_by_reference"][ref_model].keys()) for s in seeds)
            )
        )
        for h in ("h1", "h5", "h10"):
            res[h] = {}
            for met in ("crps", "wql", "winkler", "fz0"):
                res[h][met] = {}
                for comp in comps:
                    dm_stats = []
                    holm_sig = 0
                    dm_pos_sig = 0
                    for s in seeds:
                        pw = reports[s]["pairwise_by_reference"][ref_model][comp][h][met]
                        dm_val = float(pw["dm_statistic"])
                        dm_stats.append(dm_val)
                        if bool(pw.get("dm_reject_holm", False)):
                            holm_sig += 1
                            if dm_val > 0:
                                dm_pos_sig += 1
                    res[h][met][comp] = {
                        "dm_stat": ms(dm_stats),
                        "holm_sig_any": holm_sig,
                        "holm_sig_pos": dm_pos_sig,
                        "n_seeds": len(seeds),
                    }
        return res

    # s416 CI vs Channel-Mixing architectural screening (N=300, seed 42, 18 models)
    s416_raw = load_json("artifacts/runs/stage1_oos_s416_ablation_c300_s42/oos_report.json")
    s416_out: dict[str, Any] = {}
    for m, md in s416_raw["models"].items():
        c_cnt = sum(
            1
            for h in ("h1", "h5", "h10")
            for met in ("crps", "wql", "winkler", "fz0")
            if m in s416_raw["mcs"][h][met]["mcs_names"]
        )
        s416_out[m] = {
            "cal_crps": float(md["cal_crps"]),
            "cal_wql": float(md["cal_wql"]),
            "cal_winkler": float(md["cal_winkler"]),
            "cal_fz0": float(md["cal_fz0"]),
            "cal_winkler_h1": float(md["cal_winkler_h1"]),
            "cal_fz0_h1": float(md["cal_fz0_h1"]),
            "left_dq_h1": float(md["left_dq_oos_pass_rate_h1"]),
            "cal_mcs_12": int(c_cnt),
        }

    # N=100 3-seed canonical
    c100_reports = {
        s: load_json(f"artifacts/runs/stage1_oos_level3_c100_canonical_s{s}/oos_report.json")
        for s in SEEDS_3
    }
    c100_agg: dict[str, Any] = {}
    for m in ("patchtst_c100_none", "patchtst_c100_msgca"):
        c100_agg[m] = {
            k: ms([c100_reports[s]["models"][m][k] for s in SEEDS_3])
            for k in ("cal_crps", "cal_winkler", "cal_fz0", "cal_coverage", "left_dq_oos_pass_rate_h1")
        }

    # Pool lambda ablation (seed 42)
    pool_ablation: dict[str, Any] = {}
    for lam_tag in ("l025", "l050", "l075", "l100"):
        p = Path(f"artifacts/runs/stage1_oos_level3_pool_{lam_tag}/oos_report.json")
        if p.exists():
            r = load_json(p)
            m0 = "patchtst_msgca_v1" if "patchtst_msgca_v1" in r["models"] else next(iter(r["models"].keys()))
            pool_ablation[lam_tag] = {
                "model": m0,
                "cal_crps": float(r["models"][m0]["cal_crps"]),
                "cal_winkler": float(r["models"][m0]["cal_winkler"]),
                "cal_fz0": float(r["models"][m0]["cal_fz0"]),
                "cal_coverage": float(r["models"][m0]["cal_coverage"]),
                "cal_mpiw": float(r["models"][m0]["cal_mpiw"]),
                "left_dq_h1": float(r["models"][m0]["left_dq_oos_pass_rate_h1"]),
            }

    return {
        "n300_5seed_11models_uniform": agg_models(reports_5, SEEDS_5, models_5),
        "n300_3seed_20models": agg_models(reports_3, SEEDS_3, models_3),
        "pairwise_vs_patchtst_5seed_uniform": agg_pairwise(reports_5, SEEDS_5, "patchtst_msgca_v1"),
        "pairwise_vs_patchtst_3seed": agg_pairwise(reports_3, SEEDS_3, "patchtst_msgca_v1"),
        "s416_ci_vs_mixing_s42": s416_out,
        "n100_3seed": c100_agg,
        "pool_shrink_ablation": pool_ablation,
    }


def _normalize_cost_key(cost_bps: float | str) -> str:
    val = float(cost_bps)
    if abs(val - round(val)) < 1e-9:
        return f"{round(val)}bps"
    return f"{val:g}bps"


def _parse_return_key(key: str) -> tuple[str, str] | None:
    if key in _IGNORED_NPZ_KEYS:
        return None
    m = _RETURN_KEY_RE.match(key)
    if m is not None:
        return m.group(1), _normalize_cost_key(m.group(2))
    if key.endswith("bps"):
        return None
    return key, "5bps"


def load_daily_net_returns(
    report_path: str | Path,
    report: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Load per-strategy, per-cost-bps daily net return series for a Stage 2 run.

    Checks (in priority order):
    1. Companion ``daily_returns.npz`` in the same directory as ``stage2_report.json``.
    2. Top-level ``report["daily_net_returns"]`` (nested or flat keyed dict).
    3. Per-portfolio ``row["daily_net_returns"]`` entries inside ``report["portfolios"]``.

    Returns ``{strategy_name: {cost_key: 1D float64 ndarray}}``. Returns ``{}`` when absent.
    """
    rpath = Path(report_path)
    out: dict[str, dict[str, np.ndarray]] = {}

    npz_path = rpath.parent / "daily_returns.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as npz:
            for key in npz.files:
                parsed = _parse_return_key(str(key))
                if parsed is None:
                    continue
                arr = np.asarray(npz[key], dtype=np.float64)
                if arr.ndim != 1 or arr.size == 0:
                    continue
                strat, cost_key = parsed
                out.setdefault(strat, {})[cost_key] = np.ascontiguousarray(arr, dtype=np.float64)

    if report is not None:
        dnr = report.get("daily_net_returns")
        if isinstance(dnr, Mapping):
            for k, v in dnr.items():
                if isinstance(v, Mapping):
                    strat = str(k)
                    for ck, arr_like in v.items():
                        ck_s = str(ck)
                        cost_key = ck_s if ck_s.endswith("bps") else _normalize_cost_key(ck_s)
                        arr = np.asarray(arr_like, dtype=np.float64)
                        if arr.ndim == 1 and arr.size > 0:
                            out.setdefault(strat, {}).setdefault(
                                cost_key, np.ascontiguousarray(arr, dtype=np.float64)
                            )
                else:
                    parsed = _parse_return_key(str(k))
                    if parsed is None:
                        continue
                    arr = np.asarray(v, dtype=np.float64)
                    if arr.ndim == 1 and arr.size > 0:
                        strat, cost_key = parsed
                        out.setdefault(strat, {}).setdefault(
                            cost_key, np.ascontiguousarray(arr, dtype=np.float64)
                        )

        portfolios = report.get("portfolios")
        if isinstance(portfolios, Sequence):
            for row in portfolios:
                if not isinstance(row, Mapping) or "daily_net_returns" not in row:
                    continue
                raw = row.get("daily_net_returns")
                if raw is None:
                    continue
                arr = np.asarray(raw, dtype=np.float64)
                if arr.ndim != 1 or arr.size == 0:
                    continue
                strat = str(row["strategy_name"])
                cost_key = _normalize_cost_key(float(row["cost_bps"]))
                out.setdefault(strat, {}).setdefault(
                    cost_key, np.ascontiguousarray(arr, dtype=np.float64)
                )

    return out


def load_rf_daily(
    report_path: str | Path,
    report: Mapping[str, Any] | None = None,
    *,
    expected_len: int | None = None,
) -> np.ndarray | None:
    """Load the daily risk-free rate vector ``rf_daily`` aligned to daily net returns.

    Checks (in priority order):
    1. ``rf_daily`` array in companion ``daily_returns.npz``.
    2. Top-level ``report["rf_daily"]`` sequence.
    3. Constant vector ``report["config"]["risk_free_annual"] / 252.0`` (when ``expected_len`` is given).

    Returns a contiguous 1D ``float64`` array, or ``None`` when no risk-free rate is recorded.
    """
    rpath = Path(report_path)
    npz_path = rpath.parent / "daily_returns.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as npz:
            if "rf_daily" in npz.files:
                arr = np.asarray(npz["rf_daily"], dtype=np.float64)
                if arr.ndim == 1 and arr.size > 0 and np.all(np.isfinite(arr)):
                    return np.ascontiguousarray(arr, dtype=np.float64)

    if report is not None:
        raw_rf = report.get("rf_daily")
        if raw_rf is not None:
            arr = np.asarray(raw_rf, dtype=np.float64)
            if arr.ndim == 1 and arr.size > 0 and np.all(np.isfinite(arr)):
                return np.ascontiguousarray(arr, dtype=np.float64)

        cfg = report.get("config")
        if isinstance(cfg, Mapping) and expected_len is not None and int(expected_len) > 0:
            rf_ann = cfg.get("risk_free_annual")
            if rf_ann is not None and not isinstance(rf_ann, bool):
                rf_val = float(rf_ann)
                if math.isfinite(rf_val):
                    return np.full(
                        int(expected_len),
                        rf_val / TRADING_DAYS_PER_YEAR,
                        dtype=np.float64,
                    )

    return None


def compute_ensemble_daily_returns(per_seed_returns: Sequence[np.ndarray]) -> np.ndarray:
    """Form the equal-weight ensemble daily return series across seeds.

    Computes ``r_bar[t] = (1 / S) * sum_{s=1}^S r[s, t]`` over matching-length 1D arrays.
    """
    if len(per_seed_returns) == 0:
        raise ValueError("per_seed_returns must be non-empty")
    arrays = [np.asarray(r, dtype=np.float64) for r in per_seed_returns]
    for idx, arr in enumerate(arrays):
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Seed return series {idx} must be a non-empty 1D array, got shape {arr.shape}")
    expected_len = int(arrays[0].size)
    for idx, arr in enumerate(arrays[1:], start=1):
        if int(arr.size) != expected_len:
            raise ValueError(
                f"Mismatched daily return lengths across seeds: seed 0 has {expected_len}, seed {idx} has {arr.size}"
            )
    stacked = np.stack(arrays, axis=0)
    if not np.all(np.isfinite(stacked)):
        raise ValueError("per_seed_returns contains non-finite values")
    return np.ascontiguousarray(np.mean(stacked, axis=0), dtype=np.float64)


def _sample_circular_block_indices(
    t_len: int,
    block_len: int,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Generate circular block-bootstrap start offsets and effective block length."""
    b_len = min(max(1, int(block_len)), max(1, t_len // 2))
    n_blocks = math.ceil(t_len / b_len)
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, t_len, size=(int(n_boot), n_blocks), dtype=np.int64)
    return starts, b_len


def _pair_studentized_bootstrap(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    starts: np.ndarray,
    block_len: int,
    annualization: float = TRADING_DAYS_PER_YEAR,
    alternative: Literal["two-sided", "greater"] = "two-sided",
) -> dict[str, Any]:
    """Studentized circular block bootstrap (Ledoit & Wolf, 2008, Sec. 3.2) using supplied start offsets.

    Returns observed stats, raw p-value, and centered studentized bootstrap vector ``t_star``
    so joint Romano-Wolf stepdown can share identical block resamples across all hypotheses.
    Supports ``alternative="two-sided"`` and one-sided upper-tail ``alternative="greater"``.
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

    t_tilde = float(n_blocks * b_len)
    offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
    t_star = np.empty(n_boot, dtype=np.float64)

    for start_i in range(0, n_boot, _BOOT_CHUNK_SIZE):
        end_i = min(start_i + _BOOT_CHUNK_SIZE, n_boot)
        starts_c = starts[start_i:end_i]  # [C, K]
        idx_blk = (starts_c[:, :, None] + offsets) % t_len  # [C, K, b_len]
        v_blk = v_mat[idx_blk]  # [C, K, b_len, 4]
        nu_star = np.mean(v_blk, axis=(1, 2))  # [C, 4]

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
        block_sums = np.sum(v_blk - nu_star[:, None, None, :], axis=2) / math.sqrt(float(b_len))
        eta_mk = np.einsum("mkc,mc->mk", block_sums, grad_star)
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


def compute_empirical_rho_and_mdes(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    sr_ref_daily: float = 0.0,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Empirical return correlation and Memmel (2003) / Jobson-Korkie (1981) 80%-power Sharpe MDES.

    Under local null ``SR_a = SR_b = sr_ref_daily``:
        ``SE_daily = sqrt((2 * (1 - rho) + sr_ref_daily^2 * (1 - rho^2)) / T)``
        ``MDES_ann = (z_{1 - alpha/2} + z_{power}) * sqrt(annualization) * SE_daily``
    """
    a_raw = np.asarray(ret_a, dtype=np.float64)
    b_raw = np.asarray(ret_b, dtype=np.float64)
    if a_raw.ndim != 1 or b_raw.ndim != 1 or a_raw.shape != b_raw.shape:
        raise ValueError(f"ret_a and ret_b must be matching 1D arrays, got {a_raw.shape} vs {b_raw.shape}")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise ValueError(f"alpha and power must lie in (0, 1), got alpha={alpha}, power={power}")

    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    a = a_raw[finite]
    b = b_raw[finite]
    t_len = int(a.size)
    if t_len < 2:
        return {
            "rho": 0.0,
            "n_obs": float(t_len),
            "alpha": float(alpha),
            "power": float(power),
            "se_daily": float("inf"),
            "se_ann": float("inf"),
            "mdes_daily": float("inf"),
            "mdes_ann": float("inf"),
        }

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    if std_a <= 1e-12 or std_b <= 1e-12:
        rho = 0.0
    else:
        rho_raw = float(np.corrcoef(a, b)[0, 1])
        rho = float(np.clip(rho_raw, -1.0, 1.0)) if math.isfinite(rho_raw) else 0.0

    var_term = max(2.0 * (1.0 - rho) + (float(sr_ref_daily) ** 2) * (1.0 - rho * rho), 0.0)
    se_daily = math.sqrt(var_term / float(t_len))
    sqrt_ann = math.sqrt(float(annualization))
    se_ann = se_daily * sqrt_ann
    z_sum = float(stats.norm.ppf(1.0 - 0.5 * float(alpha)) + stats.norm.ppf(float(power)))
    mdes_daily = z_sum * se_daily
    mdes_ann = z_sum * se_ann
    return {
        "rho": rho,
        "n_obs": float(t_len),
        "alpha": float(alpha),
        "power": float(power),
        "se_daily": se_daily,
        "se_ann": se_ann,
        "mdes_daily": mdes_daily,
        "mdes_ann": mdes_ann,
    }


def ledoit_wolf_sharpe_test(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    *,
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    annualization: float = TRADING_DAYS_PER_YEAR,
    alternative: Literal["two-sided", "greater"] = "two-sided",
) -> dict[str, float]:
    """Studentized circular block-bootstrap Ledoit & Wolf (2008) Sharpe difference test."""
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    a_raw = np.asarray(ret_a, dtype=np.float64)
    b_raw = np.asarray(ret_b, dtype=np.float64)
    if a_raw.ndim != 1 or b_raw.ndim != 1 or a_raw.shape != b_raw.shape:
        raise ValueError(f"ret_a and ret_b must be matching 1D arrays, got {a_raw.shape} vs {b_raw.shape}")

    finite = np.isfinite(a_raw) & np.isfinite(b_raw)
    t_len = int(np.sum(finite))
    starts, eff_block_len = _sample_circular_block_indices(max(t_len, 2), block_len, int(n_boot), int(seed))
    res = _pair_studentized_bootstrap(
        a_raw[finite],
        b_raw[finite],
        starts=starts,
        block_len=eff_block_len,
        annualization=annualization,
        alternative=alternative,
    )
    power_stats = compute_empirical_rho_and_mdes(a_raw, b_raw, annualization=annualization)
    return {
        "delta_sharpe": float(res["delta_sharpe"]),
        "sharpe_a": float(res["sharpe_a"]),
        "sharpe_b": float(res["sharpe_b"]),
        "t_stat": float(res["t_obs"]),
        "se_daily": float(res["se_daily"]),
        "p_value": float(res["p_value"]),
        "n_obs": float(res["n_obs"]),
        "n_boot": float(int(n_boot)),
        "block_len": float(eff_block_len),
        "rho": float(power_stats["rho"]),
        "mdes_ann": float(power_stats["mdes_ann"]),
    }


def romano_wolf_stepdown(
    pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    annualization: float = TRADING_DAYS_PER_YEAR,
    alternative: Literal["two-sided", "greater"] = "two-sided",
) -> dict[str, dict[str, float]]:
    """Romano & Wolf (2005, 2016) studentized stepdown FWER-adjusted p-values.

    Shares identical circular block-bootstrap indices across all hypotheses in ``pairs`` to capture
    exact cross-strategy dependence. Guarantees ``p_raw <= p_rw <= 1.0`` and monotone stepdown
    ordering (if ``t_obs[i] >= t_obs[j]`` then ``p_rw[i] <= p_rw[j]``).
    Supports ``alternative="two-sided"`` and one-sided upper-tail ``alternative="greater"``.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', got {alternative!r}")
    if len(pairs) == 0:
        return {}
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")

    cleaned: list[tuple[str, np.ndarray, np.ndarray]] = []
    expected_len: int | None = None
    for label, a_like, b_like in pairs:
        a = np.asarray(a_like, dtype=np.float64)
        b = np.asarray(b_like, dtype=np.float64)
        if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
            raise ValueError(f"Pair {label!r} must be matching 1D arrays, got {a.shape} vs {b.shape}")
        if expected_len is None:
            expected_len = int(a.size)
        elif int(a.size) != expected_len:
            raise ValueError(
                f"All Romano-Wolf pairs must share equal length T; {label!r} has {a.size} != {expected_len}"
            )
        cleaned.append((str(label), a, b))

    assert expected_len is not None
    starts, eff_block_len = _sample_circular_block_indices(
        max(expected_len, 2), block_len, int(n_boot), int(seed)
    )

    stats_list: list[dict[str, Any]] = []
    for label, a, b in cleaned:
        res = _pair_studentized_bootstrap(
            a,
            b,
            starts=starts,
            block_len=eff_block_len,
            annualization=annualization,
            alternative=alternative,
        )
        res["label"] = label
        stats_list.append(res)

    n_hyp = len(stats_list)
    order = sorted(
        range(n_hyp),
        key=lambda i: (
            1 if bool(stats_list[i]["degenerate"]) else 0,
            -float(stats_list[i]["t_obs"]),
            str(stats_list[i]["label"]),
        ),
    )

    # Exclude degenerate hypotheses from the stepdown running-max vector so zero columns never distort active tests.
    active_count = sum(1 for i in order if not bool(stats_list[i]["degenerate"]))
    running_max: np.ndarray | None = None
    if active_count > 0:
        t_star_active = np.stack([stats_list[i]["t_star"] for i in order[:active_count]], axis=0)  # [S_act, B]
        running_max = np.empty_like(t_star_active)
        running_max[-1] = t_star_active[-1]
        for j in range(active_count - 2, -1, -1):
            running_max[j] = np.maximum(t_star_active[j], running_max[j + 1])

    p_rw_sorted = np.empty(n_hyp, dtype=np.float64)
    prev_p = 0.0
    for j, idx in enumerate(order):
        item = stats_list[idx]
        if bool(item["degenerate"]) or running_max is None:
            p_tilde = 1.0
        else:
            t_obs = float(item["t_obs"])
            exceed = int(np.sum(running_max[j] >= t_obs - 1e-12))
            p_tilde = float(np.clip((1 + exceed) / (int(n_boot) + 1), 0.0, 1.0))
        p_adj = min(max(prev_p, p_tilde, float(item["p_value"])), 1.0)
        p_rw_sorted[j] = p_adj
        prev_p = p_adj

    out: dict[str, dict[str, float]] = {}
    for rank, idx in enumerate(order):
        item = stats_list[idx]
        out[str(item["label"])] = {
            "delta_sharpe": float(item["delta_sharpe"]),
            "sharpe_a": float(item["sharpe_a"]),
            "sharpe_b": float(item["sharpe_b"]),
            "t_stat": float(item["t_obs"]),
            "se_daily": float(item["se_daily"]),
            "p_raw": float(item["p_value"]),
            "p_rw": float(p_rw_sorted[rank]),
            "step_rank": float(rank + 1),
            "n_obs": float(item["n_obs"]),
            "n_boot": float(int(n_boot)),
            "block_len": float(eff_block_len),
        }
    return out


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
    with the Lo (2002) / Bailey & López de Prado (2014) non-normal PSR variance scaling.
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
    """Compute correlation-adjusted effective number of independent trials ``N_eff`` (spectral participation ratio; Meucci 2009 / Random Matrix Theory, not Bailey & López de Prado 2014 Appendix A.3).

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
    confidence: float = 0.95,
    annualization: float = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) and Minimum Track Record Length (MinTRL).

    Uses Pearson kurtosis (``kurt = 3.0`` for Gaussian) in the Mertens (2002) variance factor:
        ``V = 1 - skew * SR_daily + ((kurt - 1) / 4) * SR_daily^2``
        ``DSR = Phi((SR_daily - SR_0) * sqrt(T - 1) / sqrt(V))``
        ``MinTRL = 1 + V * (z_{confidence} / (SR_daily - SR_0))^2`` (daily observations; ``inf`` if ``SR <= SR_0``)
    """
    r_raw = np.asarray(returns, dtype=np.float64)
    if r_raw.ndim != 1:
        raise ValueError(f"returns must be a 1D array, got shape {r_raw.shape}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    n_trials_f = float(n_trials)
    if not math.isfinite(n_trials_f) or n_trials_f < 1.0:
        raise ValueError(f"n_trials must be finite and >= 1, got {n_trials}")

    r = r_raw[np.isfinite(r_raw)]
    t_len = int(r.size)
    sqrt_ann = math.sqrt(float(annualization))

    if t_len < 4:
        return {
            "dsr": 0.5,
            "psr_zero": 0.5,
            "mintrl_days": float("inf"),
            "mintrl_years": float("inf"),
            "sr_daily": 0.0,
            "sr_annual": 0.0,
            "sr0_daily": float(sr_benchmark_daily),
            "sr0_annual": float(sr_benchmark_daily) * sqrt_ann,
            "skewness": 0.0,
            "kurtosis_pearson": 3.0,
            "n_trials": n_trials_f,
            "n_obs": float(t_len),
        }

    std_r = float(np.std(r, ddof=1))
    if not math.isfinite(std_r) or std_r <= 1e-12:
        return {
            "dsr": 0.0,
            "psr_zero": 0.0,
            "mintrl_days": float("inf"),
            "mintrl_years": float("inf"),
            "sr_daily": 0.0,
            "sr_annual": 0.0,
            "sr0_daily": float(sr_benchmark_daily),
            "sr0_annual": float(sr_benchmark_daily) * sqrt_ann,
            "skewness": 0.0,
            "kurtosis_pearson": 3.0,
            "n_trials": n_trials_f,
            "n_obs": float(t_len),
        }

    sr_daily = float(np.mean(r)) / std_r
    skew_raw = float(stats.skew(r, bias=False))
    kurt_raw = float(stats.kurtosis(r, fisher=False, bias=False))
    skew = skew_raw if math.isfinite(skew_raw) else 0.0
    kurt = kurt_raw if (math.isfinite(kurt_raw) and kurt_raw >= 1.0) else 3.0

    if n_trials_f > 1.0 and sr_trials_std_daily is not None and sr_trials_std_daily > 0.0 and math.isfinite(sr_trials_std_daily):
        ev_mult = exact_iid_normal_max(n_trials_f)
        sr0_daily = float(sr_trials_std_daily) * ev_mult
    else:
        sr0_daily = float(sr_benchmark_daily)

    var_factor = max(1.0 - skew * sr_daily + 0.25 * (kurt - 1.0) * sr_daily * sr_daily, 1e-12)
    denom = math.sqrt(var_factor)
    sqrt_tm1 = math.sqrt(float(t_len - 1))

    dsr = float(stats.norm.cdf(((sr_daily - sr0_daily) * sqrt_tm1) / denom))
    psr_zero = float(stats.norm.cdf((sr_daily * sqrt_tm1) / denom))

    z_conf = float(stats.norm.ppf(float(confidence)))
    diff = sr_daily - sr0_daily
    if diff > 1e-12:
        mintrl_days = 1.0 + var_factor * ((z_conf / diff) ** 2)
        mintrl_years = mintrl_days / float(annualization)
    else:
        mintrl_days = float("inf")
        mintrl_years = float("inf")

    return {
        "dsr": dsr,
        "psr_zero": psr_zero,
        "mintrl_days": mintrl_days,
        "mintrl_years": mintrl_years,
        "sr_daily": sr_daily,
        "sr_annual": sr_daily * sqrt_ann,
        "sr0_daily": sr0_daily,
        "sr0_annual": sr0_daily * sqrt_ann,
        "skewness": skew,
        "kurtosis_pearson": kurt,
        "n_trials": n_trials_f,
        "n_obs": float(t_len),
    }


def _json_safe_float(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _pick_strategy(available: Sequence[str], candidates: Sequence[str]) -> str | None:
    avail_set = set(available)
    for cand in candidates:
        if cand in avail_set:
            return cand
    return None


def compute_cross_group_paired_controls(
    group_ensemble_returns: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    *,
    block_len: int = DEFAULT_BLOCK_LEN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    cost_key: str = "5bps",
) -> dict[str, dict[str, float]]:
    """Run paired studentized LW bootstrap tests comparing neural+LoRA groups against GARCH-X+LoRA.

    Expects daily **excess** return series (``net_return - rf_daily``) as returned by
    ``agg_stage2_group(..., return_ensemble_series=True)``.
    """
    results: dict[str, dict[str, float]] = {}
    garch_groups = [g for g in group_ensemble_returns if "garch_x" in g.lower()]
    if not garch_groups:
        return results

    for g_name, g_strats in group_ensemble_returns.items():
        if "garch_x" in g_name.lower():
            continue
        g_ref: str | None = None
        for tag in ("h10_k5", "h5_k10", "h10_k10", "h5_k5"):
            if tag in g_name:
                matches = [gg for gg in garch_groups if tag in gg]
                if matches:
                    g_ref = matches[0]
                    break
        if g_ref is None:
            continue

        ref_strats = group_ensemble_returns[g_ref]
        for sname in _CROSS_GROUP_NEURAL_LORA_STRATS:
            if (
                sname in g_strats
                and cost_key in g_strats[sname]
                and sname in ref_strats
                and cost_key in ref_strats[sname]
            ):
                ret_a = g_strats[sname][cost_key]
                ret_b = ref_strats[sname][cost_key]
                if ret_a.shape != ret_b.shape:
                    continue
                key = f"{g_name}_vs_{g_ref}__{sname}__{cost_key}"
                results[key] = ledoit_wolf_sharpe_test(
                    ret_a,
                    ret_b,
                    block_len=block_len,
                    n_boot=n_boot,
                    seed=seed,
                )
    return results


@overload
def agg_stage2_group(
    paths: list[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_BOOT_SEED,
    dsr_n_trials: int | None = None,
    dsr_n_trials_ref: int = DEFAULT_DSR_N_TRIALS_REF,
    sr_trials_std_ref_daily: float | None = None,
    return_ensemble_series: Literal[False] = False,
) -> dict[str, Any]: ...


@overload
def agg_stage2_group(
    paths: list[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_BOOT_SEED,
    dsr_n_trials: int | None = None,
    dsr_n_trials_ref: int = DEFAULT_DSR_N_TRIALS_REF,
    sr_trials_std_ref_daily: float | None = None,
    return_ensemble_series: Literal[True],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]: ...


def agg_stage2_group(
    paths: list[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    block_len: int = DEFAULT_BLOCK_LEN,
    seed: int = DEFAULT_BOOT_SEED,
    dsr_n_trials: int | None = None,
    dsr_n_trials_ref: int = DEFAULT_DSR_N_TRIALS_REF,
    sr_trials_std_ref_daily: float | None = None,
    return_ensemble_series: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    reports = [load_json(p) for p in paths]
    per_seed_ret_maps = [load_daily_net_returns(p, r) for p, r in zip(paths, reports, strict=True)]
    out: dict[str, Any] = {"n_seeds": len(reports), "run_ids": [r["run_id"] for r in reports]}

    # Calibration ladder
    cal_out: dict[str, Any] = {}
    for cal_k in ("Cal-0", "Cal-1", "Cal-2", "Cal-3", "Cal-4", "Cal-5"):
        if all(cal_k in r.get("calibration_ladder", {}) for r in reports):
            cal_out[cal_k] = {
                k: ms([float(r["calibration_ladder"][cal_k][k]) for r in reports])
                for k in (
                    "joint_coverage", "portfolio_bound_coverage",
                    "ew_portfolio_bound_coverage", "avg_radius", "avg_joint_radius",
                )
                if k in reports[0]["calibration_ladder"][cal_k]
            }
    out["calibration_ladder"] = cal_out

    # Active-factor LoRA telemetry (v2.2+)
    lora_keys = (
        "n_steps", "n_factor_active_steps", "mean_b_std_fro_norm",
        "delta_w_fro_norm", "n_lora_bars", "n_cal_warmup_bars",
        "initial_loss", "final_loss",
    )
    if all("lora_summary" in r and isinstance(r["lora_summary"], dict) for r in reports):
        out["lora_summary"] = {
            lk: ms([float(r["lora_summary"][lk]) for r in reports])
            for lk in lora_keys
            if all(lk in r["lora_summary"] and r["lora_summary"][lk] is not None for r in reports)
        }

    # Portfolios by (strategy_name, cost_bps)
    port_out: dict[str, Any] = {}
    ensemble_returns: dict[str, dict[str, np.ndarray]] = {}
    ensemble_tests: dict[str, Any] = {}
    paired_controls: dict[str, Any] = {}
    strat_names = sorted({p["strategy_name"] for p in reports[0]["portfolios"]})
    pval_keys = tuple(f"lw_pval_vs_{suffix}" for suffix in BENCHMARK_KEY_SUFFIX.values())
    p_metrics_base = [
        "net_annual_return", "net_annual_vol", "net_sharpe", "sortino",
        "max_drawdown", "calmar", "var_5pct", "cvar_5pct",
        "avg_one_way_turnover", "avg_n_eff", "avg_leverage_c",
        "joint_coverage", "portfolio_bound_coverage", "avg_radius", "avg_solver_ms",
    ]
    any_ensemble_tested = False
    any_legacy_fallback = False

    for sname in strat_names:
        port_out[sname] = {}

    for bps in (0.0, 5.0, 10.0):
        cost_key = _normalize_cost_key(bps)
        for sname in strat_names:
            rows = []
            for r in reports:
                m_rows = [
                    p for p in r["portfolios"]
                    if p["strategy_name"] == sname and abs(p["cost_bps"] - bps) < 1e-9
                ]
                if m_rows:
                    rows.append(m_rows[0])
            if not rows:
                continue
            entry: dict[str, Any] = {}
            for k in p_metrics_base:
                vals = [float(rw[k]) for rw in rows if k in rw and rw[k] is not None]
                if vals:
                    entry[k] = ms(vals)
            for pk in pval_keys:
                vals = [float(rw[pk]) for rw in rows if pk in rw and rw[pk] is not None]
                if vals:
                    entry[f"{pk}_legacy_arithmetic_mean"] = ms(vals)
            port_out[sname][cost_key] = entry

        cost_ensemble: dict[str, np.ndarray] = {}
        for sname in strat_names:
            if all(sname in rmap and cost_key in rmap[sname] for rmap in per_seed_ret_maps):
                try:
                    cost_ensemble[sname] = compute_ensemble_daily_returns(
                        [rmap[sname][cost_key] for rmap in per_seed_ret_maps]
                    )
                except ValueError:
                    continue

        if cost_ensemble:
            any_ensemble_tested = True
            sample_len = int(next(iter(cost_ensemble.values())).size)
            seed_rfs: list[np.ndarray] = []
            for p_i, r_i in zip(paths, reports, strict=True):
                rf_i = load_rf_daily(p_i, r_i, expected_len=sample_len)
                if rf_i is not None:
                    if int(rf_i.size) != sample_len:
                        raise ValueError(
                            f"rf_daily length mismatch in {p_i}: got {rf_i.size}, expected {sample_len}"
                        )
                    seed_rfs.append(rf_i)

            if len(seed_rfs) == len(reports):
                rf_ens: np.ndarray | None = compute_ensemble_daily_returns(seed_rfs)
                rf_subtracted = bool(np.any(np.abs(rf_ens) > 0.0))
                rf_annual_mean = float(np.mean(rf_ens) * TRADING_DAYS_PER_YEAR)
            elif len(seed_rfs) == 0:
                rf_ens = None
                rf_subtracted = False
                rf_annual_mean = 0.0
            else:
                raise ValueError(
                    f"Inconsistent rf_daily availability across seeds in run group {out['run_ids']!r}"
                )

            cost_excess: dict[str, np.ndarray] = {}
            for sname, ens_ret in cost_ensemble.items():
                if rf_ens is not None:
                    if ens_ret.shape != rf_ens.shape:
                        raise ValueError(
                            f"rf_daily shape {rf_ens.shape} != strategy {sname!r} return shape {ens_ret.shape}"
                        )
                    exc = np.ascontiguousarray(ens_ret - rf_ens, dtype=np.float64)
                else:
                    exc = ens_ret
                cost_excess[sname] = exc
                ensemble_returns.setdefault(sname, {})[cost_key] = exc

            # Candidate-only Port-* family for DSR n_trials & primary one-sided Romano-Wolf FWER.
            cand_excess = {s: r for s, r in cost_excess.items() if s.startswith("Port-")}
            trial_excess = cand_excess if cand_excess else cost_excess
            n_trials_scope = "port_candidates_only" if cand_excess else "all_strategies"
            family_srs_daily = [
                float(np.mean(r)) / float(np.std(r, ddof=1))
                for r in trial_excess.values()
                if r.size >= 4 and float(np.std(r, ddof=1)) > 1e-12
            ]
            n_trials_intra = max(len(family_srs_daily), 1)
            n_trials = max(1, int(dsr_n_trials)) if dsr_n_trials is not None else n_trials_intra
            n_trials_matched = max(max(1, int(dsr_n_trials_ref)), n_trials_intra)
            n_trials_full = max(len(cost_excess), 1)
            sr_trials_std_daily = (
                float(np.std(family_srs_daily, ddof=1)) if len(family_srs_daily) >= 2 else None
            )
            sr_std_for_ref = (
                float(sr_trials_std_ref_daily)
                if (sr_trials_std_ref_daily is not None and math.isfinite(sr_trials_std_ref_daily))
                else sr_trials_std_daily
            )
            sr_std_ref_source = (
                "explicit_ref"
                if (sr_trials_std_ref_daily is not None and math.isfinite(sr_trials_std_ref_daily))
                else "intra_run"
            )
            corr_intra = _compute_trial_correlation_matrix(trial_excess)
            n_eff_trials = min(max(compute_effective_n_trials(trial_excess), 1.0), float(n_trials_intra))
            e_max_corr_intra = exact_corr_normal_max(corr_intra, n_mc=100_000, seed=42) if corr_intra is not None else 0.0

            cost_test_summary: dict[str, Any] = {
                "method": "ensemble_return_bootstrap",
                "primary_rw_alternative": "greater",
                "primary_rw_family": n_trials_scope,
                "n_boot": int(n_boot),
                "block_len": int(block_len),
                "n_seeds": len(reports),
                "n_trials": n_trials,
                "n_trials_intra_run": n_trials_intra,
                "n_trials_matched_n14": n_trials_matched,
                "n_eff_trials": float(n_eff_trials),
                "n_trials_full": n_trials_full,
                "n_trials_scope": n_trials_scope,
                "sr_trials_std_daily": sr_trials_std_daily,
                "dsr_matched_n14_sr_std_source": sr_std_ref_source,
                "rf_subtracted": rf_subtracted,
                "rf_annual_mean": rf_annual_mean,
                "dsr_mintrl": {},
                "vs_benchmarks": {},
                "vs_benchmarks_two_sided_full": {},
            }

            for sname, exc_ret in cost_excess.items():
                dm = compute_dsr_and_mintrl(
                    exc_ret,
                    n_trials=n_trials,
                    sr_trials_std_daily=sr_trials_std_daily,
                )
                dm_intra = compute_dsr_and_mintrl(
                    exc_ret,
                    n_trials=n_trials_intra,
                    sr_trials_std_daily=sr_trials_std_daily,
                )
                dm_matched = compute_dsr_and_mintrl(
                    exc_ret,
                    n_trials=n_trials_matched,
                    sr_trials_std_daily=sr_std_for_ref,
                )
                dm_neff = compute_dsr_and_mintrl(
                    exc_ret,
                    n_trials=n_eff_trials,
                    sr_trials_std_daily=sr_trials_std_daily,
                )
                dm_corr_val: float | None = None
                t_obs_c = int(dm["n_obs"])
                if t_obs_c >= 4:
                    sr_h = float(dm["sr_daily"])
                    sk_v = float(dm["skewness"])
                    ku_v = float(dm["kurtosis_pearson"])
                    vf = max(1.0 - sk_v * sr_h + 0.25 * (ku_v - 1.0) * (sr_h * sr_h), 1e-8)
                    sqrt_tm1 = math.sqrt(float(t_obs_c - 1))
                    sr0_c = e_max_corr_intra / sqrt_tm1
                    val_c = float(stats.norm.cdf((sr_h - sr0_c) * sqrt_tm1 / math.sqrt(vf)))
                    dm_corr_val = val_c if math.isfinite(val_c) else None
                dm_json: dict[str, Any] = {k: _json_safe_float(v) for k, v in dm.items()}
                dm_json["dsr_intra_run_n_trials"] = _json_safe_float(dm_intra["dsr"])
                dm_json["dsr_matched_n14"] = _json_safe_float(dm_matched["dsr"])
                dm_json["dsr_n_eff"] = _json_safe_float(dm_neff["dsr"])
                dm_json["dsr_corr_intra"] = _json_safe_float(dm_corr_val)
                dm_json["n_eff_trials"] = float(n_eff_trials)
                cost_test_summary["dsr_mintrl"][sname] = dm_json
                if sname in port_out and cost_key in port_out[sname]:
                    port_out[sname][cost_key]["ensemble_dsr"] = dm_json["dsr"]
                    port_out[sname][cost_key]["dsr_intra_run_n_trials"] = dm_json["dsr_intra_run_n_trials"]
                    port_out[sname][cost_key]["dsr_matched_n14"] = dm_json["dsr_matched_n14"]
                    port_out[sname][cost_key]["dsr_n_eff"] = dm_json["dsr_n_eff"]
                    port_out[sname][cost_key]["dsr_corr_intra"] = dm_json["dsr_corr_intra"]
                    port_out[sname][cost_key]["n_eff_trials"] = float(n_eff_trials)
                    port_out[sname][cost_key]["ensemble_psr_zero"] = dm_json["psr_zero"]
                    port_out[sname][cost_key]["ensemble_mintrl_days"] = dm_json["mintrl_days"]
                    port_out[sname][cost_key]["ensemble_mintrl_years"] = dm_json["mintrl_years"]
                    port_out[sname][cost_key]["ensemble_sharpe"] = dm_json["sr_annual"]
                    port_out[sname][cost_key]["rf_subtracted"] = rf_subtracted

            for bench_name in BENCHMARK_STRATEGIES:
                if bench_name not in cost_excess:
                    continue
                bench_ret = cost_excess[bench_name]
                suffix = BENCHMARK_KEY_SUFFIX[bench_name]
                pairs_port: list[tuple[str, np.ndarray, np.ndarray]] = [
                    (sname, exc_ret, bench_ret)
                    for sname, exc_ret in trial_excess.items()
                    if sname != bench_name and exc_ret.shape == bench_ret.shape
                ]
                pairs_full: list[tuple[str, np.ndarray, np.ndarray]] = [
                    (sname, exc_ret, bench_ret)
                    for sname, exc_ret in cost_excess.items()
                    if sname != bench_name and exc_ret.shape == bench_ret.shape
                ]
                if not pairs_full:
                    continue

                # Secondary diagnostic: two-sided full strategy family.
                rw_full_res = romano_wolf_stepdown(
                    pairs_full,
                    block_len=block_len,
                    n_boot=n_boot,
                    seed=seed,
                    alternative="two-sided",
                )
                bench_full_block: dict[str, Any] = {}
                for sname, rw_item in rw_full_res.items():
                    pwr = compute_empirical_rho_and_mdes(cost_excess[sname], bench_ret)
                    combined_full = {
                        **rw_item,
                        "rho": float(pwr["rho"]),
                        "mdes_ann": _json_safe_float(pwr["mdes_ann"]),
                        "method": "ensemble_return_bootstrap",
                        "alternative": "two-sided",
                        "family_scope": "all_strategies",
                        "rf_subtracted": rf_subtracted,
                    }
                    bench_full_block[sname] = combined_full
                    if sname in port_out and cost_key in port_out[sname]:
                        port_out[sname][cost_key][f"rw_pval_vs_{suffix}_two_sided_full"] = float(rw_item["p_rw"])
                        if sname not in trial_excess:
                            port_out[sname][cost_key][f"lw_pval_vs_{suffix}"] = {
                                "mean": float(rw_item["p_raw"]),
                                "value": float(rw_item["p_raw"]),
                                "p_rw": float(rw_item["p_rw"]),
                                "delta_sharpe": float(rw_item["delta_sharpe"]),
                                "t_stat": float(rw_item["t_stat"]),
                                "rho": float(pwr["rho"]),
                                "mdes_ann": _json_safe_float(pwr["mdes_ann"]),
                                "method": "ensemble_return_bootstrap",
                                "alternative": "two-sided",
                                "family_scope": "all_strategies",
                                "rf_subtracted": rf_subtracted,
                                "n_seeds": len(reports),
                                "n_obs": int(rw_item["n_obs"]),
                                "n_boot": int(n_boot),
                                "block_len": int(rw_item["block_len"]),
                            }
                cost_test_summary["vs_benchmarks_two_sided_full"][bench_name] = bench_full_block

                # Primary: one-sided (alternative="greater") candidate-only Port-* Romano-Wolf stepdown.
                if pairs_port:
                    rw_res = romano_wolf_stepdown(
                        pairs_port,
                        block_len=block_len,
                        n_boot=n_boot,
                        seed=seed,
                        alternative="greater",
                    )
                    bench_block: dict[str, Any] = {}
                    for sname, rw_item in rw_res.items():
                        pwr = compute_empirical_rho_and_mdes(cost_excess[sname], bench_ret)
                        combined = {
                            **rw_item,
                            "rho": float(pwr["rho"]),
                            "mdes_ann": _json_safe_float(pwr["mdes_ann"]),
                            "method": "ensemble_return_bootstrap",
                            "alternative": "greater",
                            "family_scope": n_trials_scope,
                            "rf_subtracted": rf_subtracted,
                        }
                        bench_block[sname] = combined
                        if sname in port_out and cost_key in port_out[sname]:
                            port_out[sname][cost_key][f"lw_pval_vs_{suffix}"] = {
                                "mean": float(rw_item["p_raw"]),
                                "value": float(rw_item["p_raw"]),
                                "p_rw": float(rw_item["p_rw"]),
                                "delta_sharpe": float(rw_item["delta_sharpe"]),
                                "t_stat": float(rw_item["t_stat"]),
                                "rho": float(pwr["rho"]),
                                "mdes_ann": _json_safe_float(pwr["mdes_ann"]),
                                "method": "ensemble_return_bootstrap",
                                "alternative": "greater",
                                "family_scope": n_trials_scope,
                                "rf_subtracted": rf_subtracted,
                                "n_seeds": len(reports),
                                "n_obs": int(rw_item["n_obs"]),
                                "n_boot": int(n_boot),
                                "block_len": int(rw_item["block_len"]),
                            }
                            port_out[sname][cost_key][f"rw_pval_vs_{suffix}"] = float(rw_item["p_rw"])
                    cost_test_summary["vs_benchmarks"][bench_name] = bench_block

            cost_paired: dict[str, Any] = {}
            paired_rw_inputs: list[tuple[str, np.ndarray, np.ndarray]] = []
            available_names = sorted(cost_excess.keys())
            for pair_label, cand_a, cand_b in _PAIRED_CONTROL_SPECS:
                sa = _pick_strategy(available_names, cand_a)
                sb = _pick_strategy(available_names, cand_b)
                if sa is not None and sb is not None and cost_excess[sa].shape == cost_excess[sb].shape:
                    paired_rw_inputs.append((pair_label, cost_excess[sa], cost_excess[sb]))
                    cost_paired[pair_label] = {
                        "strategy_a": sa,
                        "strategy_b": sb,
                        "rf_subtracted": rf_subtracted,
                        **ledoit_wolf_sharpe_test(
                            cost_excess[sa],
                            cost_excess[sb],
                            block_len=block_len,
                            n_boot=n_boot,
                            seed=seed,
                        ),
                    }
            if paired_rw_inputs:
                paired_rw_greater = romano_wolf_stepdown(
                    paired_rw_inputs,
                    block_len=block_len,
                    n_boot=n_boot,
                    seed=seed,
                    alternative="greater",
                )
                paired_rw_two_sided = romano_wolf_stepdown(
                    paired_rw_inputs,
                    block_len=block_len,
                    n_boot=n_boot,
                    seed=seed,
                    alternative="two-sided",
                )
                cost_test_summary["paired_rw_stepdown"] = paired_rw_greater
                cost_test_summary["paired_rw_stepdown_two_sided"] = paired_rw_two_sided
                for pair_label, pair_rec in cost_paired.items():
                    if pair_label in paired_rw_greater:
                        pair_rec["p_rw"] = float(paired_rw_greater[pair_label]["p_rw"])
                        pair_rec["p_raw_greater"] = float(paired_rw_greater[pair_label]["p_raw"])
                    if pair_label in paired_rw_two_sided:
                        pair_rec["p_rw_two_sided"] = float(paired_rw_two_sided[pair_label]["p_rw"])
            if cost_paired:
                paired_controls[cost_key] = cost_paired

            ensemble_tests[cost_key] = cost_test_summary
        else:
            has_legacy_pvals = False
            for sname in strat_names:
                if cost_key not in port_out[sname]:
                    continue
                entry = port_out[sname][cost_key]
                for pk in pval_keys:
                    legacy_key = f"{pk}_legacy_arithmetic_mean"
                    if legacy_key in entry:
                        has_legacy_pvals = True
                        entry[pk] = {
                            **entry[legacy_key],
                            "method": "legacy_arithmetic_mean_untested",
                            "warning": (
                                "Arithmetic mean of per-seed p-values is invalid for hypothesis testing; "
                                "re-run with daily_returns.npz for v2.4 ensemble-return testing."
                            ),
                        }
            if has_legacy_pvals:
                any_legacy_fallback = True

    out["portfolios"] = port_out
    if any_ensemble_tested and not any_legacy_fallback:
        out["ensemble_testing_mode"] = "ensemble_return_bootstrap"
    elif any_ensemble_tested and any_legacy_fallback:
        out["ensemble_testing_mode"] = "mixed_ensemble_and_legacy_untested"
    else:
        out["ensemble_testing_mode"] = "legacy_arithmetic_mean_untested"
        out["ensemble_testing_warning"] = (
            "Missing daily_returns.npz / daily_net_returns; falling back to legacy_arithmetic_mean_untested "
            "(arithmetic p-value averaging across seeds is invalid for hypothesis testing)."
        )
        warnings.warn(
            f"Run group {out['run_ids']!r} lacks daily_returns.npz / daily_net_returns; "
            "labeling p-values as legacy_arithmetic_mean_untested.",
            UserWarning,
            stacklevel=2,
        )

    if ensemble_tests:
        out["ensemble_tests"] = ensemble_tests
    if paired_controls:
        out["paired_controls"] = paired_controls

    # Per-seed win counts (Port-5 vs Port-4, Port-3 vs classical baselines at 5 bps)
    wins: dict[str, int] = {}
    if "Port-5" in strat_names and "Port-4" in strat_names:
        wins["port5_gt_port4_5bps"] = sum(
            1
            for r in reports
            if next(p for p in r["portfolios"] if p["strategy_name"] == "Port-5" and abs(p["cost_bps"] - 5.0) < 1e-9)["net_sharpe"]
            > next(p for p in r["portfolios"] if p["strategy_name"] == "Port-4" and abs(p["cost_bps"] - 5.0) < 1e-9)["net_sharpe"]
        )
    if "Port-3" in strat_names and "equal_weight_1_n" in strat_names:
        for base in ("equal_weight_1_n", "gjr_garch_risk_parity", "ewma20_risk_parity", "ledoit_wolf_min_var", "ledoit_wolf_min_var_capped", "hist_min_cvar", "hist_min_cvar_capped"):
            if base in strat_names:
                wins[f"port3_gt_{base}_5bps"] = sum(
                    1
                    for r in reports
                    if next(p for p in r["portfolios"] if p["strategy_name"] == "Port-3" and abs(p["cost_bps"] - 5.0) < 1e-9)["net_sharpe"]
                    > next(p for p in r["portfolios"] if p["strategy_name"] == base and abs(p["cost_bps"] - 5.0) < 1e-9)["net_sharpe"]
                )
    out["seed_wins"] = wins

    # Per-fold returns at 5 bps
    pf_out: dict[str, Any] = {}
    yearly_strats = (
        "Port-0", "Port-3", "Port-3b_funnel", "Port-3c_funnel_cal5", "Port-4", "Port-5",
        "equal_weight_1_n", "gjr_garch_risk_parity", "ewma20_risk_parity",
        "ledoit_wolf_min_var", "ledoit_wolf_min_var_capped",
        "hist_min_cvar", "hist_min_cvar_capped",
    )
    for fold_idx, year in ((1, "2021"), (2, "2022"), (3, "2023")):
        pf_out[year] = {}
        for sname in yearly_strats:
            rets, dds, srs = [], [], []
            for r in reports:
                fkeys = [fk for fk in r["folds"] if f"fold_{fold_idx}" in fk]
                if not fkeys:
                    continue
                fdict = r["folds"][fkeys[0]]
                m_rows = [
                    p for p in fdict["portfolios"]
                    if p["strategy_name"] == sname and abs(p["cost_bps"] - 5.0) < 1e-9
                ]
                if m_rows:
                    rets.append(float(m_rows[0]["net_annual_return"]))
                    dds.append(float(m_rows[0]["max_drawdown"]))
                    srs.append(float(m_rows[0]["net_sharpe"]))
            if rets:
                pf_out[year][sname] = {"ret": ms(rets), "maxdd": ms(dds), "sharpe": ms(srs)}
    out["per_year_5bps"] = pf_out
    if return_ensemble_series:
        return out, ensemble_returns
    return out


def extract_stage2() -> dict[str, Any]:
    groups = {
        # v2.2 OpenReview Matrix (36 runs @ 52f9fa1)
        # Block A: Matched all-4 upstream models at headline (h=10, K=5, λ=0.90)
        "v22_patchtst_msgca_h10_k5": [f"artifacts/runs/stage2_v22_patchtst_msgca_h10_ewma90_k5_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_timemixer_msgca_h10_k5": [f"artifacts/runs/stage2_v22_timemixer_msgca_h10_ewma90_k5_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_patchtst_direct_h10_k5": [f"artifacts/runs/stage2_v22_patchtst_direct_h10_ewma90_k5_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_garch_x_h10_k5_s42": ["artifacts/runs/stage2_v22_garch_x_h10_ewma90_k5_s42/stage2_report.json"],
        # Block B: K=10 & h=5 regimes
        "v22_patchtst_msgca_h10_k10": [f"artifacts/runs/stage2_v22_patchtst_msgca_h10_ewma90_k10_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_patchtst_msgca_h5_k10": [f"artifacts/runs/stage2_v22_patchtst_msgca_h5_ewma90_k10_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_timemixer_msgca_h5_k5": [f"artifacts/runs/stage2_v22_timemixer_msgca_h5_ewma90_k5_s{s}/stage2_report.json" for s in SEEDS_5],
        "v22_garch_x_h5_k10_s42": ["artifacts/runs/stage2_v22_garch_x_h5_ewma90_k10_s42/stage2_report.json"],
        # Block C: Stress tests (seed 42)
        "v22_patchtst_msgca_h10_k5_rf003_s42": ["artifacts/runs/stage2_v22_patchtst_msgca_h10_ewma90_k5_rf003_s42/stage2_report.json"],
        "v22_patchtst_msgca_h10_k5_wmax010_s42": ["artifacts/runs/stage2_v22_patchtst_msgca_h10_ewma90_k5_wmax010_s42/stage2_report.json"],
        "v22_patchtst_msgca_h10_k5_shrunkmu_s42": ["artifacts/runs/stage2_v22_patchtst_msgca_h10_ewma90_k5_shrunkmu_s42/stage2_report.json"],
        "v22_patchtst_msgca_h5_ewma0_k10_s42": ["artifacts/runs/stage2_v22_patchtst_msgca_h5_ewma0_k10_s42/stage2_report.json"],
        # Retained v2.0 / v2.1 sensitivity grids (EWMA λ=0.0/0.75/0.94, joint_radius, scale_sigmah)
        "v21_ewma75_k10_s42": ["artifacts/runs/stage2_v21_ablation_ewma75_k10_s42/stage2_report.json"],
        "v21_ewma94_k10_s42": ["artifacts/runs/stage2_v21_ablation_ewma94_k10_s42/stage2_report.json"],
        "v20_patchtst_msgca_h5_risk_only": [f"artifacts/runs/stage2_v2_patchtst_msgca_h5_risk_only_s{s}/stage2_report.json" for s in SEEDS_5],
        "v20_patchtst_msgca_h10_risk_only": [f"artifacts/runs/stage2_v2_patchtst_msgca_h10_risk_only_s{s}/stage2_report.json" for s in SEEDS_5],
        "v20_ablation_joint_radius_s42": ["artifacts/runs/stage2_v2_ablation_joint_radius_s42/stage2_report.json"],
        "v20_ablation_scale_sigmah_s42": ["artifacts/runs/stage2_v2_ablation_scale_sigmah_s42/stage2_report.json"],
    }
    stage2_out: dict[str, Any] = {}
    group_ensemble_series: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for k, v in groups.items():
        agg_res, ens_series = agg_stage2_group(v, return_ensemble_series=True)
        stage2_out[k] = agg_res
        if ens_series:
            group_ensemble_series[k] = ens_series

    cross_paired = compute_cross_group_paired_controls(group_ensemble_series)
    if cross_paired:
        stage2_out["cross_group_paired_controls"] = cross_paired
    return stage2_out


def fmt_p(val: float | None, *, method: str | None = None) -> str:
    if val is None:
        return "—"
    if method == "legacy_arithmetic_mean_untested":
        return f"{val:.3f}*"
    return f"{val:.3f}"


def _agg_s1_models_v242(
    reports: Mapping[int, Mapping[str, Any]],
    seeds: Sequence[int],
    model_names: Sequence[str],
    metrics: Sequence[str],
    *,
    include_mcs: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in model_names:
        entry: dict[str, Any] = {"n_seeds": len(seeds)}
        for k in metrics:
            vals = [float(reports[s]["models"][m][k]) for s in seeds if m in reports[s]["models"] and k in reports[s]["models"][m]]
            if vals:
                entry[k] = ms(vals)
        if include_mcs:
            h1_crps_hits = sum(
                1 for s in seeds if m in reports[s].get("mcs", {}).get("h1", {}).get("crps", {}).get("mcs_names", [])
            )
            h10_crps_hits = sum(
                1 for s in seeds if m in reports[s].get("mcs", {}).get("h10", {}).get("crps", {}).get("mcs_names", [])
            )
            entry["mcs_h1_crps_hits"] = int(h1_crps_hits)
            entry["mcs_h10_crps_hits"] = int(h10_crps_hits)
        out[m] = entry
    return out


def extract_v242() -> dict[str, Any]:
    """Load exact v2.4.2 rev. R0 Stage 1, Stage 2, Track 06, OOD 5.3C-1, and PIT-300 SSOT metrics."""
    s1_metrics = (
        "raw_crps", "cal_crps", "cal_wql", "cal_fz0", "cal_fz0_h1",
        "cal_coverage", "cal_mpiw", "left_dq_oos_pass_rate_h1",
        "left_dq_oos_pass_rate_h10", "left_z2_boot_pass_rate_h1",
        "left_z2_nonoverlap_pass_rate_h10",
    )

    # Table 1A: Survivor-299 champions (5 seeds) + Tier R1 controls (1 seed)
    champ_5 = {s: load_json(f"artifacts/runs/v241_s1_oos_c299_champions_s{s}/oos_report.json") for s in SEEDS_5}
    r1_core = {42: load_json("artifacts/runs/v241_s1_oos_c299_tier_r1_core/oos_report.json")}
    lgbm_mm = {42: load_json("artifacts/runs/v241_s1_oos_c299_lgbm_multimodal/oos_report.json")}
    table1a: dict[str, Any] = {}
    table1a.update(_agg_s1_models_v242(
        champ_5, SEEDS_5,
        ("patchtst_msgca", "timemixer_msgca", "patchtst_msgca_d1shift", "patchtst_none"),
        s1_metrics,
    ))
    table1a.update(_agg_s1_models_v242(
        r1_core, [42],
        ("garch_x_rolling", "asym_har_skew_t", "garch_x_frozen", "lgbm_qr_volmacro", "gjr_garch_frozen", "caviar_as", "qr_ridge"),
        s1_metrics,
    ))
    table1a.update(_agg_s1_models_v242(lgbm_mm, [42], ("lgbm_qr_multimodal",), s1_metrics))

    # Clean gamma=0.0 lambda_pool sweep (s42)
    gamma0_sweep: dict[str, Any] = {}
    for tag in ("lam0p0", "lam0p25", "lam0p50", "lam0p75", "lam1p0"):
        r = load_json(f"artifacts/runs/v241_s1_oos_c299_gamma0_{tag}_s42/oos_report.json")
        m0 = "patchtst_msgca" if "patchtst_msgca" in r["models"] else next(iter(r["models"].keys()))
        d = r["models"][m0]
        gamma0_sweep[tag] = {
            k: float(d[k])
            for k in ("cal_crps", "cal_wql", "cal_fz0_h1", "cal_coverage", "left_dq_oos_pass_rate_h1", "left_z2_boot_pass_rate_h1")
        }

    # Table 1B: Tier R2 3-seed retrains vs canonical patchtst_msgca
    r2_3 = {s: load_json(f"artifacts/runs/v242_s1_oos_c299_tier_r2_s{s}/oos_report.json") for s in SEEDS_3}
    table1b = _agg_s1_models_v242(
        r2_3, SEEDS_3,
        ("patchtst_msgca", "r2_d1native_patchtst_msgca", "r2_timexer_msgca"),
        s1_metrics,
        include_mcs=True,
    )
    for comp in ("r2_d1native_patchtst_msgca", "r2_timexer_msgca"):
        pw_out: dict[str, Any] = {}
        for met in ("crps", "wql", "fz0"):
            dms = [float(r2_3[s]["pairwise_by_reference"]["patchtst_msgca"][comp]["h1"][met]["dm_statistic"]) for s in SEEDS_3]
            rejs = sum(
                1 for s in SEEDS_3
                if bool(r2_3[s]["pairwise_by_reference"]["patchtst_msgca"][comp]["h1"][met].get("dm_reject_holm", False))
            )
            pw_out[f"h1_{met}"] = {"dm_stat": ms(dms), "holm_rejects": int(rejs), "n_seeds": len(SEEDS_3)}
        table1b[comp]["pairwise_vs_patchtst_msgca"] = pw_out

    # Track 06 Stage 1 c299 matched 3-seed
    t06_s1_3 = {s: load_json(f"artifacts/runs/t06_s1_oos_c299_t3_t4_s{s}/oos_report.json") for s in SEEDS_3}
    track06_s1_c299 = _agg_s1_models_v242(
        t06_s1_3, SEEDS_3,
        ("patchtst_msgca", "t3_msgca_surprise", "t4_contagion_msgca"),
        s1_metrics,
    )

    # Table 3A-1: OOD 5.3C-1 Stage 1 (3-seed neural + 1-seed econ, full + buckets A/B/C)
    ood_metrics = ("cal_crps", "cal_wql", "cal_fz0_h1", "cal_coverage")
    ood_neural_models = ("patchtst_msgca", "timemixer_msgca", "patchtst_none", "t4_contagion_msgca", "t3_msgca_surprise")
    ood_econ_models = ("garch_x", "asym_har")
    ood_s1: dict[str, Any] = {}
    for scope, n_pat, e_pat in (
        ("full", "artifacts/runs/v242_s1_oos_ood53c1_5m_s{s}/oos_report.json", "artifacts/runs/v241_s1_oos_ood53c1_multimodal/oos_report.json"),
        ("bucket_a", "artifacts/runs/v242_s1_oos_ood53c1_5m_bucket_a_s{s}/oos_report.json", "artifacts/runs/v241_s1_oos_ood53c1_bucket_a/oos_report.json"),
        ("bucket_b", "artifacts/runs/v242_s1_oos_ood53c1_5m_bucket_b_s{s}/oos_report.json", "artifacts/runs/v241_s1_oos_ood53c1_bucket_b/oos_report.json"),
        ("bucket_c", "artifacts/runs/v242_s1_oos_ood53c1_5m_bucket_c_s{s}/oos_report.json", "artifacts/runs/v241_s1_oos_ood53c1_bucket_c/oos_report.json"),
    ):
        n_reps = {s: load_json(n_pat.format(s=s)) for s in SEEDS_3}
        e_reps = {42: load_json(e_pat)}
        block = _agg_s1_models_v242(n_reps, SEEDS_3, ood_neural_models, ood_metrics)
        block.update(_agg_s1_models_v242(e_reps, [42], ood_econ_models, ood_metrics))
        ood_s1[scope] = block

    # Table 3B: PIT-300 Stage 1 & Survivorship Delta
    pit_s1_raw = load_json("artifacts/runs/v241_s1_oos_pit300_multimodal/oos_report.json")
    pit_delta = load_json("artifacts/runs/pit_300/v241_pit300_survivorship_delta.json")

    # Stage 2 RW summary & T06 head-to-head JSON (SSOT)
    rw = load_json("artifacts/runs/v242_ensemble_romano_wolf_summary.json")
    t06_h2h = load_json("artifacts/runs/t06_v242_head_to_head_lw_tests.json")
    groups = rw["groups"]
    pools = rw["cross_family_pools"]

    def _grp_summary(gkey: str, *, strat: str = "Port-3", pool_id: str | None = None) -> dict[str, Any]:
        g = groups[gkey]
        p5 = g["portfolios"][strat]["5bps"]
        p10 = g["portfolios"][strat]["10bps"]
        p4_5 = g["portfolios"]["Port-4"]["5bps"]
        p4_10 = g["portfolios"]["Port-4"]["10bps"]
        lw5 = g["portfolios"]["ledoit_wolf_min_var_capped"]["5bps"]
        rec: dict[str, Any] = {
            "group_key": gkey,
            "n_seeds": int(g["n_seeds"]),
            "lw_cap_sr5": float(lw5["net_sharpe"]["mean"]),
            "p3_sr5": p5["net_sharpe"],
            "p3_sr10": p10["net_sharpe"],
            "p3_ret5": p5["net_annual_return"],
            "p3_vol5": p5["net_annual_vol"],
            "p3_to": p5["avg_one_way_turnover"],
            "p3_mdd5": p5["max_drawdown"],
            "p3_cvar5": p5["cvar_5pct"],
            "p4_sr5": p4_5["net_sharpe"],
            "p4_sr10": p4_10["net_sharpe"],
            "p4_ret5": p4_5["net_annual_return"],
            "p4_vol5": p4_5["net_annual_vol"],
            "p4_mdd5": p4_5["max_drawdown"],
            "p4_to": p4_5["avg_one_way_turnover"],
            "per_year_5bps": g.get("per_year_5bps", {}),
        }
        if pool_id and pool_id in pools and gkey in pools[pool_id]["per_group"]:
            pg = pools[pool_id]["per_group"][gkey]
            rec["pool_p3"] = pg
        p4_pool = pool_id.replace("_p3", "_p4") if pool_id and pool_id.endswith("_p3") else None
        if p4_pool and p4_pool in pools and gkey in pools[p4_pool]["per_group"]:
            rec["pool_p4"] = pools[p4_pool]["per_group"][gkey]
        return rec

    table2_keys = (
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
    )
    table2 = {k: _grp_summary(k, pool_id="c299_table2_p3") for k in table2_keys}

    # Reference baselines on Survivor-299 & OOD 5.3C-1 (5 bps, T+1 + rf_daily)
    c299_ref_g = groups["v241_c299_timemixer_msgca_5s"]["portfolios"]
    ood_ref_g = groups["v242_ood53c1_timemixer_msgca_static_ewma090_3s"]["portfolios"]
    def _extract_bm(pdict: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        out_bm: dict[str, Any] = {}
        for bk in keys:
            b = pdict[bk]["5bps"]
            out_bm[bk] = {
                "net_sharpe": float(b["net_sharpe"]["mean"]),
                "net_annual_return": float(b["net_annual_return"]["mean"]),
                "net_annual_vol": float(b["net_annual_vol"]["mean"]),
                "max_drawdown": float(b["max_drawdown"]["mean"]),
                "cvar_5pct": float(b["cvar_5pct"]["mean"]),
                "avg_one_way_turnover": float(b["avg_one_way_turnover"]["mean"]),
            }
        return out_bm

    c299_benchmarks = _extract_bm(c299_ref_g, (
        "equal_weight_1_n", "ledoit_wolf_min_var_capped", "ledoit_wolf_min_var",
        "ewma20_risk_parity", "gjr_garch_risk_parity", "hist_min_cvar_capped", "hist_min_cvar",
    ))
    ood_benchmarks = _extract_bm(ood_ref_g, ("equal_weight_1_n", "ledoit_wolf_min_var_capped"))

    # Calibration ladder & Port-0..Port-5 coverage under symmetric v2.4.1/v2.4.2 c299 protocol
    g_pt5 = groups["v241_c299_patchtst_msgca_5s"]
    c299_cal_ladder = g_pt5["calibration_ladder"]
    c299_port_ladder = {
        pk: {
            "portfolio_bound_coverage": g_pt5["portfolios"][pk]["5bps"]["portfolio_bound_coverage"],
            "avg_leverage_c": g_pt5["portfolios"][pk]["5bps"]["avg_leverage_c"],
            "net_sharpe": g_pt5["portfolios"][pk]["5bps"]["net_sharpe"],
            "max_drawdown": g_pt5["portfolios"][pk]["5bps"]["max_drawdown"],
        }
        for pk in ("Port-0", "Port-1", "Port-2", "Port-3", "Port-4", "Port-5")
    }

    # OOD 5.3C-1 Table 3A-2 (24 groups: 6 families x 4 modes)
    ood_keys = (
        "v242_ood53c1_t3_base_3s", "v242_ood53c1_t3_static_ewma090_3s",
        "v242_ood53c1_t3_t2fix_b050_3s", "v242_ood53c1_t3_t2fix_b000_3s",
        "v242_ood53c1_timemixer_msgca_base_3s", "v242_ood53c1_timemixer_msgca_static_ewma090_3s",
        "v242_ood53c1_timemixer_msgca_t2fix_b050_3s", "v242_ood53c1_timemixer_msgca_t2fix_b000_3s",
        "v242_ood53c1_patchtst_none_base_3s", "v242_ood53c1_patchtst_none_static_ewma090_3s",
        "v242_ood53c1_patchtst_none_t2fix_b050_3s", "v242_ood53c1_patchtst_none_t2fix_b000_3s",
        "v242_ood53c1_t4_base_3s", "v242_ood53c1_t4_static_ewma090_3s",
        "v242_ood53c1_t4_t2fix_b050_3s", "v242_ood53c1_t4_t2fix_b000_3s",
        "v242_ood53c1_patchtst_msgca_base_3s", "v242_ood53c1_patchtst_msgca_static_ewma090_3s",
        "v242_ood53c1_patchtst_msgca_t2fix_b050_3s", "v242_ood53c1_patchtst_msgca_t2fix_b000_3s",
        "v241_ood53c1_garch_x", "v242_ood53c1_garch_x_static_ewma090",
        "v242_ood53c1_garch_x_t2fix_b050", "v242_ood53c1_garch_x_t2fix_b000",
    )
    table3a2_ood = {k: _grp_summary(k, pool_id="ood53c1_24_p3") for k in ood_keys}

    # Additional Track 06 ADR-025 Table 2 T3 3-seed groups for fig3/fig4
    t3_c299_keys = (
        "t06_c299_t3_3s",
        "v242_c299_t3_static_ewma090_3s",
        "v242_c299_t3_t2fix_b050_3s",
        "v242_c299_t3_t2fix_b000_3s",
    )
    t3_c299 = {k: _grp_summary(k, pool_id="c299_adr025_p3") for k in t3_c299_keys}

    # PIT-300 Stage 2 summary
    pit_s2 = {
        k: {
            "lw_cap_sr5": float(groups[k]["portfolios"]["ledoit_wolf_min_var_capped"]["5bps"]["net_sharpe"]["mean"]),
            **{
                pk: {
                    "net_sharpe": float(groups[k]["portfolios"][pk]["5bps"]["net_sharpe"]["mean"]),
                    "max_drawdown": float(groups[k]["portfolios"][pk]["5bps"]["max_drawdown"]["mean"]),
                    "dsr_14": float(groups[k]["portfolios"][pk]["5bps"]["dsr_matched_n14"]),
                    "dsr_corr_intra": float(groups[k]["portfolios"][pk]["5bps"]["dsr_corr_intra"]),
                    "n_eff_trials": float(groups[k]["portfolios"][pk]["5bps"]["n_eff_trials"]),
                }
                for pk in ("Port-3", "Port-4", "Port-5")
                if pk in groups[k]["portfolios"]
            },
        }
        for k in ("v241_pit300_patchtst_msgca_s42", "v241_pit300_garch_x")
    }

    return {
        "schema_version": rw.get("schema_version", "v2.4.2-wave-d"),
        "params": rw.get("params", {}),
        "cross_family_pools_meta": {
            pid: {k: v for k, v in pdata.items() if k != "per_group"}
            for pid, pdata in pools.items()
        },
        "stage1_table1a_c299": table1a,
        "stage1_gamma0_lambda_sweep_s42": gamma0_sweep,
        "stage1_table1b_tier_r2_3s": table1b,
        "stage1_track06_c299_3s": track06_s1_c299,
        "stage1_table3a1_ood53c1": ood_s1,
        "stage1_pit300": _agg_s1_models_v242(
            {42: pit_s1_raw}, [42], ("patchtst_msgca_s42", "patchtst_none_s42", "garch_x"), s1_metrics,
        ),
        "pit300_survivorship_delta": pit_delta["survivorship"],
        "stage2_table2_c299": table2,
        "stage2_c299_benchmarks": c299_benchmarks,
        "stage2_c299_cal_ladder": c299_cal_ladder,
        "stage2_c299_port_ladder": c299_port_ladder,
        "stage2_t3_c299_3s": t3_c299,
        "stage2_table3a2_ood53c1": table3a2_ood,
        "stage2_ood53c1_benchmarks": ood_benchmarks,
        "stage2_pit300": pit_s2,
        "track06_h2h_survivor_299": t06_h2h["survivor_299"],
        "track06_h2h_ood_53c1_3seed": t06_h2h["ood_53c1_3seed"],
        "track06_h2h_extra_paired_tests": t06_h2h.get("extra_paired_tests", {}),
    }


def build_v242_markdown_section(v: dict[str, Any]) -> list[str]:
    lines: list[str] = [
        "# Verified Programmatic Evidence Pack (`v2.4.2` rev. `R0`, `N = 299`, Symmetric `emb=23/val1`, `T+1 + rf_daily`)",
        "",
        "> Generated strictly from frozen JSON artifacts (`v242_ensemble_romano_wolf_summary.json`, `t06_v242_head_to_head_lw_tests.json`, `v241/v242/t06` Stage 1 OOS reports, `v241_pit300_survivorship_delta.json`). ZERO hand-transcribed numbers.",
        "",
        "## V2.4.2 Table 1A — Stage 1 OOS (`N = 299`, `--exclude-tickers BSV`, `Hommel`, `mc_samples = 2500`)",
        "",
        "| Model | Seeds | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (h=1) | CalCov | MPIW | DQ (h=1) | DQ (h=10) | Z2 Boot (h=1) | Z2 NonOv (h=10) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m, d in sorted(v["stage1_table1a_c299"].items(), key=lambda kv: kv[1]["cal_crps"]["mean"]):
        lines.append(
            f"| `{m}` | {d['n_seeds']} | {d['raw_crps']['mean']:.5f} | {d['cal_crps']['mean']:.5f} | "
            f"{d['cal_wql']['mean']:.5f} | {d['cal_fz0']['mean']:.4f} | {d['cal_fz0_h1']['mean']:.4f} | "
            f"{100*d['cal_coverage']['mean']:.2f}% | {d['cal_mpiw']['mean']:.5f} | "
            f"{100*d['left_dq_oos_pass_rate_h1']['mean']:.1f}% | {100*d['left_dq_oos_pass_rate_h10']['mean']:.1f}% | "
            f"{100*d['left_z2_boot_pass_rate_h1']['mean']:.1f}% | {100*d['left_z2_nonoverlap_pass_rate_h10']['mean']:.1f}% |"
        )

    lines += [
        "",
        "## V2.4.2 Table 1B — Stage 1 `Tier R2` 3-Seed Retrains vs. Canonical `patchtst_msgca` (`N = 299`)",
        "",
        "| Model | Seeds | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (h=1) | CalCov | MPIW | DQ (h=1) | Z2 Boot (h=1) | MCS h1.crps | DM h1.crps | DM h1.wql | DM h1.fz0 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ("patchtst_msgca", "r2_d1native_patchtst_msgca", "r2_timexer_msgca"):
        d = v["stage1_table1b_tier_r2_3s"][m]
        pw = d.get("pairwise_vs_patchtst_msgca")
        dm_c = f"{pw['h1_crps']['dm_stat']['mean']:.3f}" if pw else "0.000"
        dm_w = f"{pw['h1_wql']['dm_stat']['mean']:.3f}" if pw else "0.000"
        dm_f = f"{pw['h1_fz0']['dm_stat']['mean']:.3f}" if pw else "0.000"
        lines.append(
            f"| `{m}` | {d['n_seeds']} | {d['raw_crps']['mean']:.5f} | {d['cal_crps']['mean']:.5f} | "
            f"{d['cal_wql']['mean']:.5f} | {d['cal_fz0']['mean']:.4f} | {d['cal_fz0_h1']['mean']:.4f} | "
            f"{100*d['cal_coverage']['mean']:.2f}% | {d['cal_mpiw']['mean']:.5f} | "
            f"{100*d['left_dq_oos_pass_rate_h1']['mean']:.1f}% | {100*d['left_z2_boot_pass_rate_h1']['mean']:.1f}% | "
            f"{d['mcs_h1_crps_hits']}/3 | {dm_c} | {dm_w} | {dm_f} |"
        )

    lines += [
        "",
        "## V2.4.2 Table 2 — Stage 2 Symmetric `emb=23/val1` `N = 299` Matrix (`752`d, `T+1 + rf_daily`, Pool `M = 20`)",
        "",
        "| Group | Seeds | LW-Cap SR | Port-3 SR5 | Port-3 SR10 | Port-3 TO | Port-3 MDD | Port-4 SR5 | Port-4 MDD | Joint p_RW | DSR_BLdP | DSR_corr |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, d in v["stage2_table2_c299"].items():
        pg = d.get("pool_p3", {})
        lines.append(
            f"| `{gkey}` | {d['n_seeds']} | {d['lw_cap_sr5']:+.4f} | {d['p3_sr5']['mean']:+.4f} | "
            f"{d['p3_sr10']['mean']:+.4f} | {d['p3_to']['mean']:.4f} | {100*d['p3_mdd5']['mean']:.2f}% | "
            f"{d['p4_sr5']['mean']:+.4f} | {100*d['p4_mdd5']['mean']:.2f}% | "
            f"{pg.get('p_rw_joint', float('nan')):.4f} | {pg.get('dsr_cross_bldp', float('nan')):.3f} | {pg.get('dsr_cross_corr', float('nan')):.3f} |"
        )

    bm_c = v["stage2_c299_benchmarks"]
    bm_o = v["stage2_ood53c1_benchmarks"]
    lines += [
        "",
        (
            f"*Survivor-299 benchmarks (`5 bps`, `T+1 + rf_daily`):* `1/N` `{bm_c['equal_weight_1_n']['net_sharpe']:+.4f}` (MDD `{100*bm_c['equal_weight_1_n']['max_drawdown']:.2f}%`), "
            f"`LW-Cap` `{bm_c['ledoit_wolf_min_var_capped']['net_sharpe']:+.4f}` (MDD `{100*bm_c['ledoit_wolf_min_var_capped']['max_drawdown']:.2f}%`), "
            f"`EWMA20 RP` `{bm_c['ewma20_risk_parity']['net_sharpe']:+.4f}`, `GJR-GARCH RP` `{bm_c['gjr_garch_risk_parity']['net_sharpe']:+.4f}`, "
            f"`MinCVaR Cap` `{bm_c['hist_min_cvar_capped']['net_sharpe']:+.4f}`."
        ),
        "",
        "## V2.4.2 Table 3A-1 — `OOD 5.3C-1` Stage 1 Zero-Shot Multimodal OOS (`K = 65`)",
        "",
        "| Model | Seeds | Full CRPS | Full WQL | Full FZ0_h1 | Bucket A WQL | Bucket A FZ0_h1 | Bucket B WQL | Bucket C WQL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ood_s1 = v["stage1_table3a1_ood53c1"]
    for m in ("patchtst_msgca", "timemixer_msgca", "patchtst_none", "t4_contagion_msgca", "t3_msgca_surprise", "garch_x", "asym_har"):
        f = ood_s1["full"][m]
        ba = ood_s1["bucket_a"][m]
        bb = ood_s1["bucket_b"][m]
        bc = ood_s1["bucket_c"][m]
        lines.append(
            f"| `{m}` | {f['n_seeds']} | {f['cal_crps']['mean']:.5f} | {f['cal_wql']['mean']:.5f} | {f['cal_fz0_h1']['mean']:.4f} | "
            f"{ba['cal_wql']['mean']:.5f} | {ba['cal_fz0_h1']['mean']:.4f} | {bb['cal_wql']['mean']:.5f} | {bc['cal_wql']['mean']:.5f} |"
        )

    lines += [
        "",
        "## V2.4.2 Table 3A-2 — `OOD 5.3C-1` Stage 2 3-Seed 4-Way Matrix (`64` Runs, Pool `M = 24`)",
        "",
        "| Group | Seeds | Port-3 SR5 | Port-3 SR10 | Port-3 TO | Port-3 MDD | Port-4 SR5 | Port-4 SR10 | Port-4 MDD | DSR_corr (P3) | DSR_corr (P4) | Joint p_RW (P4) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gkey, d in v["stage2_table3a2_ood53c1"].items():
        p3 = d.get("pool_p3", {})
        p4 = d.get("pool_p4", {})
        lines.append(
            f"| `{gkey}` | {d['n_seeds']} | {d['p3_sr5']['mean']:+.4f} | {d['p3_sr10']['mean']:+.4f} | "
            f"{d['p3_to']['mean']:.4f} | {100*d['p3_mdd5']['mean']:.2f}% | {d['p4_sr5']['mean']:+.4f} | "
            f"{d['p4_sr10']['mean']:+.4f} | {100*d['p4_mdd5']['mean']:.2f}% | "
            f"{p3.get('dsr_cross_corr', float('nan')):.3f} | {p4.get('dsr_cross_corr', float('nan')):.3f} | "
            f"{p4.get('p_rw_joint', float('nan')):.4f} |"
        )

    pit_d = v["pit300_survivorship_delta"]
    lines += [
        "",
        (
            f"*OOD 5.3C-1 benchmarks (`5 bps`, `T+1 + rf_daily`):* `1/N` `{bm_o['equal_weight_1_n']['net_sharpe']:+.4f}` (MDD `{100*bm_o['equal_weight_1_n']['max_drawdown']:.2f}%`), "
            f"`LW-Cap` `{bm_o['ledoit_wolf_min_var_capped']['net_sharpe']:+.4f}` (MDD `{100*bm_o['ledoit_wolf_min_var_capped']['max_drawdown']:.2f}%`)."
        ),
        "",
        "## V2.4.2 Table 3B — `PIT-300` Counterfactual (`1-seed s42`)",
        "",
        f"- Survivorship delta: `survivor_mean_loss = {pit_d['survivor_mean_loss']:.6f}`, `point_in_time_masked_mean_loss = {pit_d['point_in_time_masked_mean_loss']:.6f}`, `abs_delta = {pit_d['abs_delta']:.2e}`",
    ]
    for k, d in v["stage2_pit300"].items():
        lines.append(
            f"- `{k}` (`LW-Cap = {d['lw_cap_sr5']:+.4f}`): `Port-3 = {d['Port-3']['net_sharpe']:+.4f}`, `Port-4 = {d['Port-4']['net_sharpe']:+.4f}` (MDD `{100*d['Port-4']['max_drawdown']:.2f}%`), `Port-5 = {d['Port-5']['net_sharpe']:+.4f}`."
        )
    lines += ["", "---", ""]
    return lines


def build_markdown_summary(pack: dict[str, Any]) -> str:
    lines: list[str] = []
    if "v242" in pack:
        lines += build_v242_markdown_section(pack["v242"])
    lines += [
        "# Legacy Verified Programmatic Evidence Pack (`main @ 52f9fa1`, `v2.2-openreview-verified`)",
        "",
        "> Generated strictly from frozen JSON artifacts. ZERO hand-transcribed numbers.",
        "",
        "## 1. Stage 1 Uniform 11-Model 5-Seed Benchmark (`N = 300`, 30 Holm tests/metric across ALL 5 seeds)",
        "",
        "| Model Key | CAL CRPS | CAL WQL | CAL Winkler | CAL FZ0 | DQ h=1 (%) | Z2 h=1 (%) | Z2 all (%) | Basel Cap | CAL MCS (/12) | RAW MCS (/12) | h1 FZ0 MCS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    s1_5 = pack["stage1"]["n300_5seed_11models_uniform"]
    for m, d in sorted(s1_5.items(), key=lambda kv: kv[1]["cal_crps"]["mean"]):
        b_cap = f"{d['basel']['mean_implied_capital_var']['mean']:.4f}" if "basel" in d else "—"
        lines.append(
            f"| `{m}` | {d['cal_crps']['mean']:.6f} ± {d['cal_crps']['std']:.6f} | "
            f"{d['cal_wql']['mean']:.6f} | {d['cal_winkler']['mean']:.5f} ± {d['cal_winkler']['std']:.5f} | "
            f"{d['cal_fz0']['mean']:.5f} ± {d['cal_fz0']['std']:.5f} | "
            f"{100*d['left_dq_oos_pass_rate_h1']['mean']:.2f} ± {100*d['left_dq_oos_pass_rate_h1']['std']:.2f} | "
            f"{100*d['left_z2_pass_rate_h1']['mean']:.2f} | {100*d['left_z2_pass_rate']['mean']:.2f} | {b_cap} | "
            f"{d['cal_mcs_12']['mean']:.2f} | {d['raw_mcs_12']['mean']:.2f} | {d['h1_fz0_mcs_hits']}/5 |"
        )

    lines += [
        "",
        "## 2. Stage 1 Uniform 11-Model Pairwise DM vs `patchtst_msgca_v1` (5 Seeds, 30 Holm tests)",
        "",
        "| Competitor | h=1 CRPS DM (sig+) | h=1 Winkler DM (sig+) | h=1 FZ0 DM (sig+) | h=10 FZ0 DM (sig+) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    pw5 = pack["stage1"]["pairwise_vs_patchtst_5seed_uniform"]
    for comp in sorted(pw5["h1"]["crps"].keys()):
        c1 = pw5["h1"]["crps"][comp]
        w1 = pw5["h1"]["winkler"][comp]
        f1 = pw5["h1"]["fz0"][comp]
        f10 = pw5["h10"]["fz0"][comp]
        lines.append(
            f"| `{comp}` | {c1['dm_stat']['mean']:+.2f} ({c1['holm_sig_pos']}/5) | "
            f"{w1['dm_stat']['mean']:+.2f} ({w1['holm_sig_pos']}/5) | "
            f"{f1['dm_stat']['mean']:+.2f} ({f1['holm_sig_pos']}/5) | "
            f"{f10['dm_stat']['mean']:+.2f} ({f10['holm_sig_pos']}/5) |"
        )

    lines += [
        "",
        "## 3. Stage 1 Full 20-Model 3-Seed Ablation Matrix (`N = 300`, seeds `42, 123, 456`)",
        "",
        "| Model Key | CAL CRPS | CAL Winkler | CAL FZ0 | h1 Winkler | h1 FZ0 | h10 FZ0 | DQ h=1 (%) | Z2 all (%) | Basel Cap | CAL MCS (/12) | h1 FZ0 MCS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    s1_3 = pack["stage1"]["n300_3seed_20models"]
    for m, d in sorted(s1_3.items(), key=lambda kv: kv[1]["cal_crps"]["mean"]):
        b_cap = f"{d['basel']['mean_implied_capital_var']['mean']:.4f}" if "basel" in d else "—"
        lines.append(
            f"| `{m}` | {d['cal_crps']['mean']:.6f} ± {d['cal_crps']['std']:.6f} | "
            f"{d['cal_winkler']['mean']:.5f} | {d['cal_fz0']['mean']:.5f} | "
            f"{d['cal_winkler_h1']['mean']:.5f} | {d['cal_fz0_h1']['mean']:.5f} | {d['cal_fz0_h10']['mean']:.5f} | "
            f"{100*d['left_dq_oos_pass_rate_h1']['mean']:.2f} | {100*d['left_z2_pass_rate']['mean']:.2f} | "
            f"{b_cap} | {d['cal_mcs_12']['mean']:.2f} | {d['h1_fz0_mcs_hits']}/3 |"
        )

    lines += [
        "",
        "## 4. Stage 1 Preliminary Architectural Screening: CI vs Channel-Mixing (`s416`, `N=300`, seed 42)",
        "",
        "| Model Key | CAL CRPS | CAL Winkler | CAL FZ0 | h1 Winkler | h1 FZ0 | DQ h=1 (%) | CAL MCS (/12) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    s416 = pack["stage1"]["s416_ci_vs_mixing_s42"]
    for m, d in sorted(s416.items(), key=lambda kv: kv[1]["cal_crps"]):
        lines.append(
            f"| `{m}` | {d['cal_crps']:.6f} | {d['cal_winkler']:.5f} | {d['cal_fz0']:.5f} | "
            f"{d['cal_winkler_h1']:.5f} | {d['cal_fz0_h1']:.5f} | {100*d['left_dq_h1']:.2f} | {d['cal_mcs_12']}/12 |"
        )

    lines += [
        "",
        "## 5. Stage 1 Per-Fold Regime Breakdown (Uniform 5-Seed Mean)",
        "",
        "| Model | 2021 CRPS / Wink / FZ0 / DQ% | 2022 CRPS / Wink / FZ0 / DQ% | 2023 CRPS / Wink / FZ0 / DQ% |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m in ("patchtst_msgca_v1", "timemixer_msgca_v1", "patchtst_direct_v1", "garch_x_frozen", "gjr_garch_frozen", "lgbm_qr_multimodal"):
        if m in s1_5 and "per_fold" in s1_5[m]:
            cols = []
            for fk in ("fold_1_2021", "fold_2_2022", "fold_3_2023"):
                f = s1_5[m]["per_fold"][fk]
                cols.append(f"{f['cal_crps']['mean']:.5f} / {f['cal_winkler']['mean']:.4f} / {f['cal_fz0']['mean']:.3f} / {100*f['dq_h1_pass_rate']['mean']:.1f}%")
            lines.append(f"| `{m}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## 6. Stage 2 `v2.2` Calibration Ladder (`PatchTST-MSGCA`, `h=10, λ=0.90, K=5`, 5 Seeds, `N=299`)",
        "",
        "| Calibrator | Joint Coverage | Port Bound Cov (Worst) | EW Port Bound Cov | Avg Radius |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    cal = pack["stage2"]["v22_patchtst_msgca_h10_k5"]["calibration_ladder"]
    for ck, cd in cal.items():
        ewc = f"{cd['ew_portfolio_bound_coverage']['mean']:.3f}" if "ew_portfolio_bound_coverage" in cd else "—"
        lines.append(
            f"| `{ck}` | {cd['joint_coverage']['mean']:.3f} ± {cd['joint_coverage']['std']:.3f} | "
            f"{cd['portfolio_bound_coverage']['mean']:.3f} | {ewc} | {cd['avg_radius']['mean']:.2f} |"
        )

    lines += [
        "",
        "## 7. Stage 2 `v2.2` Complete Headline Table (`PatchTST-MSGCA`, `h=10, K=5, λ=0.90`, 5 Seeds, `5 bps`)",
        "",
        "| Strategy | Net Ret | Net Vol | Sharpe (5 bps) | Sharpe (10 bps) | MaxDD | CVaR 5% | TO | N_eff | LevC | PortBoundCov | pEW | pLW | pLWC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    g_head = pack["stage2"]["v22_patchtst_msgca_h10_k5"]
    head_order = [
        "Port-0", "Port-1", "Port-2", "Port-3", "Port-3b_funnel", "Port-3c_funnel_cal5", "Port-4", "Port-5",
        "equal_weight_1_n", "gjr_garch_risk_parity", "ewma20_risk_parity",
        "ledoit_wolf_min_var", "ledoit_wolf_min_var_capped", "hist_min_cvar", "hist_min_cvar_capped",
    ]
    for sname in head_order:
        p5 = g_head["portfolios"][sname]["5bps"]
        p10 = g_head["portfolios"][sname]["10bps"]
        pbc = f"{p5['portfolio_bound_coverage']['mean']:.3f}" if "portfolio_bound_coverage" in p5 else "—"
        pew = (
            fmt_p(p5["lw_pval_vs_ew"]["mean"], method=p5["lw_pval_vs_ew"].get("method"))
            if "lw_pval_vs_ew" in p5
            else "—"
        )
        plw = (
            fmt_p(p5["lw_pval_vs_lw_minvar"]["mean"], method=p5["lw_pval_vs_lw_minvar"].get("method"))
            if "lw_pval_vs_lw_minvar" in p5
            else "—"
        )
        plwc = (
            fmt_p(
                p5["lw_pval_vs_lw_minvar_capped"]["mean"],
                method=p5["lw_pval_vs_lw_minvar_capped"].get("method"),
            )
            if "lw_pval_vs_lw_minvar_capped" in p5
            else "—"
        )
        lines.append(
            f"| `{sname}` | {100*p5['net_annual_return']['mean']:+.2f}% | {100*p5['net_annual_vol']['mean']:.2f}% | "
            f"{p5['net_sharpe']['mean']:+.3f} ± {p5['net_sharpe']['std']:.3f} | {p10['net_sharpe']['mean']:+.3f} | "
            f"{100*p5['max_drawdown']['mean']:.2f}% | {100*p5['cvar_5pct']['mean']:.2f}% | "
            f"{100*p5['avg_one_way_turnover']['mean']:.1f}% | {p5['avg_n_eff']['mean']:.1f} | "
            f"{p5['avg_leverage_c']['mean']:.2f} | {pbc} | {pew} | {plw} | {plwc} |"
        )

    lines += [
        "",
        "## 8. Stage 2 `v2.2` Matched All-4 Upstream Models at Headline `(h=10, K=5, λ=0.90)` + Block B & Stress Tests (`5 bps`)",
        "",
        "| Run Group | Strategy | Net Ret | Net Vol | Sharpe (5 bps) | Sharpe (10 bps) | MaxDD | CVaR 5% | TO | LevC | pEW | pLW | pLWC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_v22 = [
        ("v22_patchtst_msgca_h10_k5", "Port-3"),
        ("v22_patchtst_msgca_h10_k5", "Port-4"),
        ("v22_patchtst_msgca_h10_k5", "Port-5"),
        ("v22_timemixer_msgca_h10_k5", "Port-3"),
        ("v22_timemixer_msgca_h10_k5", "Port-4"),
        ("v22_timemixer_msgca_h10_k5", "Port-5"),
        ("v22_patchtst_direct_h10_k5", "Port-3"),
        ("v22_patchtst_direct_h10_k5", "Port-4"),
        ("v22_patchtst_direct_h10_k5", "Port-5"),
        ("v22_garch_x_h10_k5_s42", "Port-3"),
        ("v22_garch_x_h10_k5_s42", "Port-4"),
        ("v22_garch_x_h10_k5_s42", "Port-5"),
        ("v22_patchtst_msgca_h10_k10", "Port-3"),
        ("v22_patchtst_msgca_h10_k10", "Port-4"),
        ("v22_patchtst_msgca_h10_k10", "Port-5"),
        ("v22_patchtst_msgca_h5_k10", "Port-3"),
        ("v22_patchtst_msgca_h5_k10", "Port-3b_funnel"),
        ("v22_patchtst_msgca_h5_k10", "Port-3c_funnel_cal5"),
        ("v22_patchtst_msgca_h5_k10", "Port-4"),
        ("v22_patchtst_msgca_h5_k10", "Port-5"),
        ("v22_timemixer_msgca_h5_k5", "Port-3"),
        ("v22_timemixer_msgca_h5_k5", "Port-4"),
        ("v22_timemixer_msgca_h5_k5", "Port-5"),
        ("v22_garch_x_h5_k10_s42", "Port-3"),
        ("v22_garch_x_h5_k10_s42", "Port-4"),
        ("v22_garch_x_h5_k10_s42", "Port-5"),
        ("v22_patchtst_msgca_h10_k5_rf003_s42", "Port-3"),
        ("v22_patchtst_msgca_h10_k5_rf003_s42", "equal_weight_1_n"),
        ("v22_patchtst_msgca_h10_k5_rf003_s42", "Port-5"),
        ("v22_patchtst_msgca_h10_k5_wmax010_s42", "Port-3"),
        ("v22_patchtst_msgca_h10_k5_wmax010_s42", "Port-5"),
        ("v22_patchtst_msgca_h10_k5_shrunkmu_s42", "Port-3"),
        ("v22_patchtst_msgca_h10_k5_shrunkmu_s42", "Port-4"),
        ("v22_patchtst_msgca_h10_k5_shrunkmu_s42", "Port-5"),
        ("v22_patchtst_msgca_h5_ewma0_k10_s42", "Port-3"),
        ("v22_patchtst_msgca_h5_ewma0_k10_s42", "Port-4"),
        ("v22_patchtst_msgca_h5_ewma0_k10_s42", "Port-5"),
        ("v21_ewma75_k10_s42", "Port-3"),
        ("v21_ewma94_k10_s42", "Port-3"),
        ("v20_patchtst_msgca_h5_risk_only", "Port-3"),
        ("v20_patchtst_msgca_h10_risk_only", "Port-3"),
        ("v20_ablation_joint_radius_s42", "Port-4"),
        ("v20_ablation_scale_sigmah_s42", "Port-3"),
    ]
    for gname, sname in rows_v22:
        g = pack["stage2"][gname]
        if sname not in g["portfolios"]:
            continue
        p5 = g["portfolios"][sname]["5bps"]
        p10 = g["portfolios"][sname]["10bps"]
        pew = (
            fmt_p(p5["lw_pval_vs_ew"]["mean"], method=p5["lw_pval_vs_ew"].get("method"))
            if "lw_pval_vs_ew" in p5
            else "—"
        )
        plw = (
            fmt_p(p5["lw_pval_vs_lw_minvar"]["mean"], method=p5["lw_pval_vs_lw_minvar"].get("method"))
            if "lw_pval_vs_lw_minvar" in p5
            else "—"
        )
        plwc = (
            fmt_p(
                p5["lw_pval_vs_lw_minvar_capped"]["mean"],
                method=p5["lw_pval_vs_lw_minvar_capped"].get("method"),
            )
            if "lw_pval_vs_lw_minvar_capped" in p5
            else "—"
        )
        lines.append(
            f"| `{gname}` (n={g['n_seeds']}) | `{sname}` | "
            f"{100*p5['net_annual_return']['mean']:+.2f}% | {100*p5['net_annual_vol']['mean']:.2f}% | "
            f"{p5['net_sharpe']['mean']:+.3f} ± {p5['net_sharpe']['std']:.3f} | {p10['net_sharpe']['mean']:+.3f} | "
            f"{100*p5['max_drawdown']['mean']:.2f}% | {100*p5['cvar_5pct']['mean']:.2f}% | "
            f"{100*p5['avg_one_way_turnover']['mean']:.1f}% | {p5['avg_leverage_c']['mean']:.2f} | "
            f"{pew} | {plw} | {plwc} |"
        )

    lines += [
        "",
        "## 9. Active-Factor `Port-5` Woodbury LoRA Telemetry (`v2.2`)",
        "",
        "| Run Group | n_steps | n_factor_active | mean `||B_t||_F` | `ΔW_F` | Port-4 Sharpe | Port-5 Sharpe | Port-5 > Port-4 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    lora_groups = [
        "v22_patchtst_msgca_h10_k5", "v22_timemixer_msgca_h10_k5", "v22_patchtst_direct_h10_k5",
        "v22_garch_x_h10_k5_s42", "v22_patchtst_msgca_h10_k10", "v22_patchtst_msgca_h5_k10",
        "v22_timemixer_msgca_h5_k5", "v22_garch_x_h5_k10_s42", "v22_patchtst_msgca_h10_k5_shrunkmu_s42",
    ]
    for gname in lora_groups:
        g = pack["stage2"][gname]
        ls = g.get("lora_summary", {})
        if not ls or "Port-5" not in g["portfolios"]:
            continue
        p4s = g["portfolios"]["Port-4"]["5bps"]["net_sharpe"]["mean"]
        p5s = g["portfolios"]["Port-5"]["5bps"]["net_sharpe"]["mean"]
        w54 = g["seed_wins"].get("port5_gt_port4_5bps", 0)
        lines.append(
            f"| `{gname}` | {ls['n_steps']['mean']:.1f} | {ls['n_factor_active_steps']['mean']:.1f} | "
            f"{ls['mean_b_std_fro_norm']['mean']:.2f} | {ls['delta_w_fro_norm']['mean']:.3f} | "
            f"{p4s:+.3f} | {p5s:+.3f} | {w54}/{g['n_seeds']} |"
        )

    lines += [
        "",
        "## 10. Stage 2 `v2.2` Per-Year Returns (`v22_patchtst_msgca_h10_k5`, 5 bps, 5 Seeds)",
        "",
        "| Strategy | 2021 Return (MaxDD) | 2022 Return (MaxDD) | 2023 Return (MaxDD) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    py = pack["stage2"]["v22_patchtst_msgca_h10_k5"]["per_year_5bps"]
    for sname in (
        "Port-0", "Port-3", "Port-4", "Port-5",
        "equal_weight_1_n", "gjr_garch_risk_parity", "ewma20_risk_parity",
        "ledoit_wolf_min_var", "ledoit_wolf_min_var_capped", "hist_min_cvar", "hist_min_cvar_capped",
    ):
        cols = [
            f"{100*py[y][sname]['ret']['mean']:+.2f}% ({100*py[y][sname]['maxdd']['mean']:.1f}%)"
            for y in ("2021", "2022", "2023")
        ]
        lines.append(f"| `{sname}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## 11. Stage 1 `N=100` Scaling (3 Seeds) & Pool-Shrinkage Ablation (seed 42)",
        "",
        "| Model (`N=100`, 3 seeds) | CAL CRPS | CAL Winkler | CAL FZ0 | CAL Coverage | DQ h=1 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m, d in pack["stage1"]["n100_3seed"].items():
        lines.append(
            f"| `{m}` | {d['cal_crps']['mean']:.6f} ± {d['cal_crps']['std']:.6f} | "
            f"{d['cal_winkler']['mean']:.5f} ± {d['cal_winkler']['std']:.5f} | "
            f"{d['cal_fz0']['mean']:.5f} ± {d['cal_fz0']['std']:.5f} | "
            f"{100*d['cal_coverage']['mean']:.2f}% | {100*d['left_dq_oos_pass_rate_h1']['mean']:.2f}% |"
        )
    lines += [
        "",
        "| `λ_pool` (seed 42, `patchtst_msgca_v1`) | CAL CRPS | CAL Winkler | CAL FZ0 | Coverage | MPIW | DQ h=1 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, d in pack["stage1"]["pool_shrink_ablation"].items():
        lines.append(
            f"| `{tag}` | {d['cal_crps']:.6f} | {d['cal_winkler']:.5f} | {d['cal_fz0']:.5f} | "
            f"{100*d['cal_coverage']:.2f}% | {d['cal_mpiw']:.5f} | {100*d['left_dq_h1']:.2f}% |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = Path("paper/diplom_v3_ru")
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = {
        "dataset_stats": load_json("artifacts/runs/level3_dataset_stats/stats.json"),
        "stage1": extract_stage1(),
        "stage2": extract_stage2(),
        "v242": extract_v242(),
    }
    (out_dir / "evidence_pack.json").write_text(
        json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = build_markdown_summary(pack)
    (out_dir / "evidence_tables.md").write_text(md, encoding="utf-8")
    print(f"Wrote {out_dir / 'evidence_pack.json'} and {out_dir / 'evidence_tables.md'} ({len(md.splitlines())} lines)")


if __name__ == "__main__":
    main()
