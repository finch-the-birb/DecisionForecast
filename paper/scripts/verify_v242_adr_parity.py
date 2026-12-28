"""Deterministic cell-by-cell & inline-prose float-parity verifier for ADR-024 & ADR-025 (v2.4.2 rev. R0).

Parses EVERY numeric Markdown data table cell in:
  - docs/adr/ADR-024-v24-unified-remediation-and-ood-stress.md
  - docs/adr/ADR-025-track06-thesis-extensions.md

PLUS verifies inline run counts, pool diagnostics, PIT-300 stats, Nested Val-2 prose numbers,
head-to-head headline prose numbers, and cost-drag shares.
Writes artifacts/runs/v242_adr_parity_report.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "artifacts" / "runs"
ADR24_PATH = REPO_ROOT / "docs" / "adr" / "ADR-024-v24-unified-remediation-and-ood-stress.md"
ADR25_PATH = REPO_ROOT / "docs" / "adr" / "ADR-025-track06-thesis-extensions.md"
SEEDS_5 = [42, 123, 456, 789, 2024]
SEEDS_3 = [42, 123, 456]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_md_tables(md_text: str) -> list[dict[str, Any]]:
    """Parse all Markdown tables with their preceding heading line."""
    lines = md_text.splitlines()
    tables: list[dict[str, Any]] = []
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading = line
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in line.strip("|").split("|")]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            tables.append({"heading": heading, "headers": headers, "rows": rows, "start_line": i + 1})
            i = j
            continue
        i += 1
    return tables


def strip_md(s: str) -> str:
    return re.sub(r"[`*]", "", s).strip()


def s1_mean(report_dirs: list[str], model: str, key: str) -> float:
    vals = [float(load_json(RUNS / d / "oos_report.json")["models"][model][key]) for d in report_dirs]
    return float(np.mean(vals))


def s1_mcs_hits(report_dirs: list[str], model: str, h: str, met: str) -> str:
    hits = sum(
        1 for d in report_dirs if model in load_json(RUNS / d / "oos_report.json")["mcs"][h][met]["mcs_names"]
    )
    return f"{hits}/{len(report_dirs)}"


def s1_dm_mean(report_dirs: list[str], ref: str, comp: str, h: str, met: str) -> float:
    if comp == ref:
        return 0.0
    vals = [
        float(load_json(RUNS / d / "oos_report.json")["pairwise_by_reference"][ref][comp][h][met]["dm_statistic"])
        for d in report_dirs
    ]
    return float(np.mean(vals))


def s2_row(run_dir: str, strat: str, bps: float) -> dict[str, Any]:
    d = load_json(RUNS / run_dir / "stage2_report.json")
    return next(r for r in d["portfolios"] if r["strategy_name"] == strat and abs(r["cost_bps"] - bps) < 1e-9)


class Checker:
    def __init__(self) -> None:
        self.checked = 0
        self.prose_checked = 0
        self.mismatches: list[dict[str, Any]] = []
        self.tables_checked: list[dict[str, Any]] = []

    def check(self, adr: str, table_name: str, row_key: str, col: str, actual_cell: str, expected: str) -> None:
        self.checked += 1
        got = strip_md(actual_cell)
        if got != expected:
            self.mismatches.append(
                {
                    "adr": adr,
                    "table": table_name,
                    "row": row_key,
                    "col": col,
                    "got": got,
                    "expected": expected,
                }
            )

    def check_prose_contains(self, adr: str, label: str, text: str, expected_substr: str) -> None:
        self.prose_checked += 1
        if expected_substr not in text:
            self.mismatches.append(
                {
                    "adr": adr,
                    "table": "PROSE",
                    "row": label,
                    "col": "substring",
                    "got": "MISSING",
                    "expected": expected_substr,
                }
            )

    def check_prose_absent(self, adr: str, label: str, text: str, forbidden_substr: str) -> None:
        self.prose_checked += 1
        if forbidden_substr in text:
            self.mismatches.append(
                {
                    "adr": adr,
                    "table": "PROSE",
                    "row": label,
                    "col": "forbidden",
                    "got": "PRESENT",
                    "expected": f"ABSENT: {forbidden_substr}",
                }
            )


def fmt_sr(v: float) -> str:
    return f"{v:+.4f}"


def fmt_pct2(v: float) -> str:
    return f"{v * 100:.2f}%"


def fmt_pct1(v: float) -> str:
    return f"{v * 100:.1f}%"


def fmt_sr_p(sr: float, p: float) -> str:
    return f"{sr:+.4f} ({p:.4f})"


def verify_adr24(chk: Checker, rw: dict[str, Any], pools: dict[str, Any]) -> str:
    md_text = ADR24_PATH.read_text(encoding="utf-8")
    tables = parse_md_tables(md_text)
    assert len(tables) == 5, f"Expected 5 tables in ADR-024, got {len(tables)}"

    # --- Table 1A ---
    t1a = tables[0]
    champ_5 = [f"v241_s1_oos_c299_champions_s{s}" for s in SEEDS_5]
    t1a_map = {
        "PatchTST + MSGCA": (champ_5, "patchtst_msgca", 5),
        "TimeMixer + MSGCA": (champ_5, "timemixer_msgca", 5),
        "PatchTST + MSGCA (D-1 shift)": (champ_5, "patchtst_msgca_d1shift", 5),
        "PatchTST (no news)": (champ_5, "patchtst_none", 5),
        "GARCH-X rolling (3 folds) (Tier R1)": (["v241_s1_oos_c299_tier_r1_core"], "garch_x_rolling", 1),
        "AsymHAR-Skew-t (Tier R1)": (["v241_s1_oos_c299_tier_r1_core"], "asym_har_skew_t", 1),
        "GARCH-X frozen": (["v241_s1_oos_c299_tier_r1_core"], "garch_x_frozen", 1),
        "LightGBM-QR 400 (multimodal) (Tier R1)": (["v241_s1_oos_c299_lgbm_multimodal"], "lgbm_qr_multimodal", 1),
        "LightGBM-QR 400 (volmacro) (Tier R1)": (["v241_s1_oos_c299_tier_r1_core"], "lgbm_qr_volmacro", 1),
        "GJR-GARCH frozen": (["v241_s1_oos_c299_tier_r1_core"], "gjr_garch_frozen", 1),
        "CAViaR-AS (Tier R1)": (["v241_s1_oos_c299_tier_r1_core"], "caviar_as", 1),
        "QR-Ridge (L=60) (Tier R1)": (["v241_s1_oos_c299_tier_r1_core"], "qr_ridge", 1),
    }
    before = chk.checked
    assert len(t1a["rows"]) == len(t1a_map)
    for row in t1a["rows"]:
        label = strip_md(row[0])
        dirs, m, n_seeds = t1a_map[label]
        chk.check("ADR-024", "Table 1A", label, "Seeds", row[1], str(n_seeds))
        chk.check("ADR-024", "Table 1A", label, "RawCRPS", row[3], f"{s1_mean(dirs, m, 'raw_crps'):.5f}")
        chk.check("ADR-024", "Table 1A", label, "CalCRPS", row[4], f"{s1_mean(dirs, m, 'cal_crps'):.5f}")
        chk.check("ADR-024", "Table 1A", label, "CalWQL", row[5], f"{s1_mean(dirs, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 1A", label, "CalFZ0", row[6], f"{s1_mean(dirs, m, 'cal_fz0'):.4f}")
        chk.check("ADR-024", "Table 1A", label, "CalFZ0 (h=1)", row[7], f"{s1_mean(dirs, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-024", "Table 1A", label, "CalCov", row[8], fmt_pct2(s1_mean(dirs, m, "cal_coverage")))
        chk.check("ADR-024", "Table 1A", label, "MPIW", row[9], f"{s1_mean(dirs, m, 'cal_mpiw'):.5f}")
        chk.check("ADR-024", "Table 1A", label, "DQ (h=1)", row[10], fmt_pct1(s1_mean(dirs, m, "left_dq_oos_pass_rate_h1")))
        chk.check("ADR-024", "Table 1A", label, "DQ (h=10)", row[11], fmt_pct1(s1_mean(dirs, m, "left_dq_oos_pass_rate_h10")))
        chk.check("ADR-024", "Table 1A", label, "Z2 Boot (h=1)", row[12], fmt_pct1(s1_mean(dirs, m, "left_z2_boot_pass_rate_h1")))
        chk.check("ADR-024", "Table 1A", label, "Z2 NonOv (h=10)", row[13], fmt_pct1(s1_mean(dirs, m, "left_z2_nonoverlap_pass_rate_h10")))
    chk.tables_checked.append({"adr": "ADR-024", "table": "Table 1A", "rows": len(t1a["rows"]), "cells": chk.checked - before})

    # --- Table 1B ---
    t1b = tables[1]
    r2_dirs = [f"v242_s1_oos_c299_tier_r2_s{s}" for s in SEEDS_3]
    t1b_map = {
        "patchtst_msgca (R2 ref)": "patchtst_msgca",
        "r2_d1native_patchtst_msgca": "r2_d1native_patchtst_msgca",
        "r2_timexer_msgca (OGM-GE)": "r2_timexer_msgca",
    }
    before = chk.checked
    assert len(t1b["rows"]) == len(t1b_map)
    for row in t1b["rows"]:
        label = strip_md(row[0])
        m = t1b_map[label]
        chk.check("ADR-024", "Table 1B", label, "Seeds", row[1], "3")
        chk.check("ADR-024", "Table 1B", label, "RawCRPS", row[2], f"{s1_mean(r2_dirs, m, 'raw_crps'):.5f}")
        chk.check("ADR-024", "Table 1B", label, "CalCRPS", row[3], f"{s1_mean(r2_dirs, m, 'cal_crps'):.5f}")
        chk.check("ADR-024", "Table 1B", label, "CalWQL", row[4], f"{s1_mean(r2_dirs, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 1B", label, "CalFZ0", row[5], f"{s1_mean(r2_dirs, m, 'cal_fz0'):.4f}")
        chk.check("ADR-024", "Table 1B", label, "CalFZ0 (h=1)", row[6], f"{s1_mean(r2_dirs, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-024", "Table 1B", label, "CalCov", row[7], fmt_pct2(s1_mean(r2_dirs, m, "cal_coverage")))
        chk.check("ADR-024", "Table 1B", label, "MPIW", row[8], f"{s1_mean(r2_dirs, m, 'cal_mpiw'):.5f}")
        chk.check("ADR-024", "Table 1B", label, "DQ (h=1)", row[9], fmt_pct1(s1_mean(r2_dirs, m, "left_dq_oos_pass_rate_h1")))
        chk.check("ADR-024", "Table 1B", label, "Z2 Boot (h=1)", row[10], fmt_pct1(s1_mean(r2_dirs, m, "left_z2_boot_pass_rate_h1")))
        chk.check("ADR-024", "Table 1B", label, "MCS h1.crps", row[11], s1_mcs_hits(r2_dirs, m, "h1", "crps"))
        chk.check("ADR-024", "Table 1B", label, "Mean DM h1.crps", row[12], f"{s1_dm_mean(r2_dirs, 'patchtst_msgca', m, 'h1', 'crps'):.3f}")
        chk.check("ADR-024", "Table 1B", label, "Mean DM h1.wql", row[13], f"{s1_dm_mean(r2_dirs, 'patchtst_msgca', m, 'h1', 'wql'):.3f}")
        chk.check("ADR-024", "Table 1B", label, "Mean DM h1.fz0", row[14], f"{s1_dm_mean(r2_dirs, 'patchtst_msgca', m, 'h1', 'fz0'):.3f}")
    chk.tables_checked.append({"adr": "ADR-024", "table": "Table 1B", "rows": len(t1b["rows"]), "cells": chk.checked - before})

    # --- Table 2 (Cross-Family Pool M=20) ---
    t2 = tables[2]
    t2_map = {
        "TimeMixer + MSGCA (base)": "v241_c299_timemixer_msgca_5s",
        "TimeMixer + MSGCA (EWMA 0.90)": "v242_c299_timemixer_msgca_static_ewma090_5s",
        "r2_timexer_msgca (base) (Tier R2)": "v242_c299_r2_timexer_msgca_base_3s",
        "r2_timexer_msgca (EWMA 0.90) (Tier R2)": "v242_c299_r2_timexer_msgca_static_ewma090_3s",
        "r2_timexer_msgca (T2 b050) (Tier R2)": "v242_c299_r2_timexer_msgca_t2fix_b050_3s",
        "r2_d1native_patchtst (base) (Tier R2)": "v242_c299_r2_d1native_patchtst_msgca_base_3s",
        "r2_d1native_patchtst (EWMA 0.90) (Tier R2)": "v242_c299_r2_d1native_patchtst_msgca_static_ewma090_3s",
        "r2_d1native_patchtst (T2 b050) (Tier R2)": "v242_c299_r2_d1native_patchtst_msgca_t2fix_b050_3s",
        "GARCH-X (base)": "v241_c299_garch_x",
        "GARCH-X (EWMA 0.90)": "v242_c299_garch_x_static_ewma090",
        "CAViaR-AS (Tier R1)": "v241_c299_caviar_as",
        "AsymHAR-Skew-t (Tier R1)": "v241_c299_asym_har",
        "PatchTST (no news, base)": "v241_c299_patchtst_none_5s",
        "PatchTST + MSGCA (base)": "v241_c299_patchtst_msgca_5s",
        "PatchTST + MSGCA (EWMA 0.90)": "v242_c299_patchtst_msgca_static_ewma090_5s",
        "LightGBM-QR 400 (multimodal)": "v241_c299_lgbm_multimodal",
        "LightGBM-QR 400 (volmacro)": "v241_c299_lgbm_volmacro",
        "PatchTST + MSGCA Nested Val-2": "v242_c299_patchtst_msgca_nested_5s",
        "TimeMixer + MSGCA Nested Val-2": "v242_c299_timemixer_msgca_nested_5s",
        "GARCH-X Nested Val-2": "v241_c299_garch_x_nested",
    }
    before = chk.checked
    assert len(t2["rows"]) == len(t2_map)
    for row in t2["rows"]:
        label = strip_md(row[0])
        g = rw[t2_map[label]]
        p = g["portfolios"]
        lw5 = p["ledoit_wolf_min_var_capped"]["5bps"]["net_sharpe"]["mean"]
        p3_5 = p["Port-3"]["5bps"]
        p3_10 = p["Port-3"]["10bps"]
        p4_5 = p["Port-4"]["5bps"]
        chk.check("ADR-024", "Table 2", label, "Seeds", row[1], str(g["n_seeds"]))
        chk.check("ADR-024", "Table 2", label, "LW-Cap SR", row[2], fmt_sr(lw5))
        chk.check("ADR-024", "Table 2", label, "Port-3 SR5", row[3], fmt_sr(p3_5["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 2", label, "Port-3 SR10", row[4], fmt_sr(p3_10["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 2", label, "Port-3 TO", row[5], f"{p3_5['avg_one_way_turnover']['mean']:.4f}")
        chk.check("ADR-024", "Table 2", label, "Port-3 MDD", row[6], fmt_pct2(p3_5["max_drawdown"]["mean"]))
        chk.check("ADR-024", "Table 2", label, "Port-4 SR5", row[7], fmt_sr(p4_5["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 2", label, "Port-4 MDD", row[8], fmt_pct2(p4_5["max_drawdown"]["mean"]))
        chk.check("ADR-024", "Table 2", label, "Joint p_RW (P3)", row[9], f"{p3_5['p_rw_joint']:.4f}")
        chk.check("ADR-024", "Table 2", label, "DSR_BLdP (M=20)", row[10], f"{p3_5['dsr_cross_bldp']:.3f}")
        chk.check("ADR-024", "Table 2", label, "DSR_corr (C_20)", row[11], f"{p3_5['dsr_cross_corr']:.3f}")
        chk.check("ADR-024", "Table 2", label, "N_eff (Meucci)", row[12], f"{p3_5['cross_family_n_eff_meucci']:.2f}")
    chk.tables_checked.append({"adr": "ADR-024", "table": "Table 2", "rows": len(t2["rows"]), "cells": chk.checked - before})

    # --- Table 3A-1 (OOD Stage 1) ---
    t3a1 = tables[3]
    ood_full = [f"v242_s1_oos_ood53c1_5m_s{s}" for s in SEEDS_3]
    ood_ba = [f"v242_s1_oos_ood53c1_5m_bucket_a_s{s}" for s in SEEDS_3]
    ood_bb = [f"v242_s1_oos_ood53c1_5m_bucket_b_s{s}" for s in SEEDS_3]
    ood_bc = [f"v242_s1_oos_ood53c1_5m_bucket_c_s{s}" for s in SEEDS_3]
    econ_full = ["v241_s1_oos_ood53c1_multimodal"]
    econ_ba = ["v241_s1_oos_ood53c1_bucket_a"]
    econ_bb = ["v241_s1_oos_ood53c1_bucket_b"]
    econ_bc = ["v241_s1_oos_ood53c1_bucket_c"]
    t3a1_map = {
        "PatchTST + MSGCA": (ood_full, ood_ba, ood_bb, ood_bc, "patchtst_msgca", 3),
        "TimeMixer + MSGCA": (ood_full, ood_ba, ood_bb, ood_bc, "timemixer_msgca", 3),
        "PatchTST (no news)": (ood_full, ood_ba, ood_bb, ood_bc, "patchtst_none", 3),
        "T4: Contagion + MSGCA": (ood_full, ood_ba, ood_bb, ood_bc, "t4_contagion_msgca", 3),
        "T3: MSGCA-Surprise": (ood_full, ood_ba, ood_bb, ood_bc, "t3_msgca_surprise", 3),
        "GARCH-X (frozen)": (econ_full, econ_ba, econ_bb, econ_bc, "garch_x", 1),
        "AsymHAR-Skew-t": (econ_full, econ_ba, econ_bb, econ_bc, "asym_har", 1),
    }
    before = chk.checked
    assert len(t3a1["rows"]) == len(t3a1_map)
    for row in t3a1["rows"]:
        label = strip_md(row[0])
        df, da, db, dc, m, n_seeds = t3a1_map[label]
        chk.check("ADR-024", "Table 3A-1", label, "Seeds", row[1], str(n_seeds))
        chk.check("ADR-024", "Table 3A-1", label, "Full CalCRPS", row[2], f"{s1_mean(df, m, 'cal_crps'):.5f}")
        chk.check("ADR-024", "Table 3A-1", label, "Full CalWQL", row[3], f"{s1_mean(df, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 3A-1", label, "Full FZ0_h1", row[4], f"{s1_mean(df, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket A CalWQL", row[5], f"{s1_mean(da, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket A FZ0_h1", row[6], f"{s1_mean(da, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket A Cov", row[7], fmt_pct2(s1_mean(da, m, "cal_coverage")))
        chk.check("ADR-024", "Table 3A-1", label, "Bucket B CalWQL", row[8], f"{s1_mean(db, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket B FZ0_h1", row[9], f"{s1_mean(db, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket C CalWQL", row[10], f"{s1_mean(dc, m, 'cal_wql'):.5f}")
        chk.check("ADR-024", "Table 3A-1", label, "Bucket C FZ0_h1", row[11], f"{s1_mean(dc, m, 'cal_fz0_h1'):.4f}")
    chk.tables_checked.append({"adr": "ADR-024", "table": "Table 3A-1", "rows": len(t3a1["rows"]), "cells": chk.checked - before})

    # --- Table 3A-2 (OOD Stage 2, Pool M=24) ---
    t3a2 = tables[4]
    t3a2_map = {
        ("T3: MSGCA-Surprise", "base"): "v242_ood53c1_t3_base_3s",
        ("T3: MSGCA-Surprise", "static_ewma090"): "v242_ood53c1_t3_static_ewma090_3s",
        ("TimeMixer + MSGCA", "base"): "v242_ood53c1_timemixer_msgca_base_3s",
        ("TimeMixer + MSGCA", "static_ewma090"): "v242_ood53c1_timemixer_msgca_static_ewma090_3s",
        ("PatchTST (no news)", "base"): "v242_ood53c1_patchtst_none_base_3s",
        ("PatchTST (no news)", "static_ewma090"): "v242_ood53c1_patchtst_none_static_ewma090_3s",
        ("T4: Contagion + MSGCA", "base"): "v242_ood53c1_t4_base_3s",
        ("T4: Contagion + MSGCA", "static_ewma090"): "v242_ood53c1_t4_static_ewma090_3s",
        ("PatchTST + MSGCA", "base"): "v242_ood53c1_patchtst_msgca_base_3s",
        ("PatchTST + MSGCA", "static_ewma090"): "v242_ood53c1_patchtst_msgca_static_ewma090_3s",
        ("GARCH-X (frozen)", "base"): "v241_ood53c1_garch_x",
        ("GARCH-X (frozen)", "static_ewma090"): "v242_ood53c1_garch_x_static_ewma090",
    }
    before = chk.checked
    assert len(t3a2["rows"]) == len(t3a2_map)
    for row in t3a2["rows"]:
        label = (strip_md(row[0]), strip_md(row[1]))
        g = rw[t3a2_map[label]]
        p3_5 = g["portfolios"]["Port-3"]["5bps"]
        p3_10 = g["portfolios"]["Port-3"]["10bps"]
        p4_5 = g["portfolios"]["Port-4"]["5bps"]
        p4_10 = g["portfolios"]["Port-4"]["10bps"]
        rk = f"{label[0]} [{label[1]}]"
        chk.check("ADR-024", "Table 3A-2", rk, "Seeds", row[2], str(g["n_seeds"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-3 SR5", row[3], fmt_sr(p3_5["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-3 SR10", row[4], fmt_sr(p3_10["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-3 TO", row[5], f"{p3_5['avg_one_way_turnover']['mean']:.4f}")
        chk.check("ADR-024", "Table 3A-2", rk, "Port-3 MDD", row[6], fmt_pct2(p3_5["max_drawdown"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-4 SR5", row[7], fmt_sr(p4_5["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-4 SR10", row[8], fmt_sr(p4_10["net_sharpe"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "Port-4 MDD", row[9], fmt_pct2(p4_5["max_drawdown"]["mean"]))
        chk.check("ADR-024", "Table 3A-2", rk, "DSR_BLdP (P3)", row[10], f"{p3_5['dsr_cross_bldp']:.3f}")
        chk.check("ADR-024", "Table 3A-2", rk, "DSR_corr (P3)", row[11], f"{p3_5['dsr_cross_corr']:.3f}")
        chk.check("ADR-024", "Table 3A-2", rk, "DSR_BLdP (P4)", row[12], f"{p4_5['dsr_cross_bldp']:.3f}")
        chk.check("ADR-024", "Table 3A-2", rk, "DSR_corr (P4)", row[13], f"{p4_5['dsr_cross_corr']:.3f}")
        chk.check("ADR-024", "Table 3A-2", rk, "Joint p_RW (P4)", row[14], f"{p4_5['p_rw_joint']:.4f}")
    chk.tables_checked.append({"adr": "ADR-024", "table": "Table 3A-2", "rows": len(t3a2["rows"]), "cells": chk.checked - before})

    # --- Inline prose & run-count assertions for ADR-024 ---
    c299_lw: dict[float, int] = {}
    ood_count = 0
    for p in sorted(RUNS.glob("*/stage2_report.json")):
        name = p.parent.name
        if not name.startswith(("v241_s2_", "v242_s2_", "t06_s2_")):
            continue
        d = load_json(p)
        lw_rows = [r for r in d["portfolios"] if r["strategy_name"] == "ledoit_wolf_min_var_capped" and abs(r["cost_bps"] - 5.0) < 1e-6]
        if not lw_rows:
            continue
        sr = round(float(lw_rows[0]["net_sharpe"]), 6)
        if "c299" in name:
            c299_lw[sr] = c299_lw.get(sr, 0) + 1
        elif "ood53c1" in name:
            ood_count += 1
    chk.check_prose_contains("ADR-024", "c299_lw_221138_count", md_text, f"`{c299_lw[0.221138]}`")
    chk.check_prose_contains("ADR-024", "c299_lw_225300_count", md_text, "`+0.225300`")
    chk.check_prose_contains("ADR-024", "c299_lw_253354_count", md_text, "`+0.253354`")
    chk.check_prose_contains("ADR-024", "c299_total_count", md_text, f"`{sum(c299_lw.values())}`")
    chk.check_prose_contains("ADR-024", "ood_total_count", md_text, f"`{ood_count}`")
    chk.check_prose_absent("ADR-024", "no_old_105_fixed", md_text, "All `105` Fixed")
    chk.check_prose_absent("ADR-024", "no_old_pareto_contrast", md_text, "pareto_tail = True")
    chk.check_prose_absent("ADR-024", "no_old_tm_nested_2699", md_text, "0.2699")
    chk.check_prose_absent("ADR-024", "no_fake_bailey_pdf", md_text, "[Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf]")
    chk.check_prose_absent("ADR-024", "no_old_colab_1289_19", md_text, "1289.19")

    # Pool diagnostics in prose
    p20 = pools["c299_table2_p3"]
    p24_3 = pools["ood53c1_24_p3"]
    p24_4 = pools["ood53c1_24_p4"]
    chk.check_prose_contains("ADR-024", "pool_m20_s_cross", md_text, f"s_cross_ann = {p20['s_cross_ann']:.4f}")
    chk.check_prose_contains("ADR-024", "pool_m20_mean_r", md_text, f"mean_offdiag_corr = {p20['mean_offdiag_corr']:.4f}")
    chk.check_prose_contains("ADR-024", "pool_m20_sr0_bldp", md_text, f"SR0_BLdP_ann = {p20['sr0_bldp_ann']:+.4f}")
    chk.check_prose_contains("ADR-024", "pool_m20_sr0_corr", md_text, f"SR0_corr_ann = {p20['sr0_corr_ann']:+.4f}")
    chk.check_prose_contains("ADR-024", "pool_m24_p3_sr0_corr", md_text, f"SR0_corr = {p24_3['sr0_corr_ann']:+.4f}")
    chk.check_prose_contains("ADR-024", "pool_m24_p4_sr0_corr", md_text, f"SR0_corr = {p24_4['sr0_corr_ann']:+.4f}")

    # Nested Val-2 prose numbers
    tm_n = rw["v242_c299_timemixer_msgca_nested_5s"]["portfolios"]["Port-3"]["5bps"]
    tm_n4 = rw["v242_c299_timemixer_msgca_nested_5s"]["portfolios"]["Port-4"]["5bps"]
    chk.check_prose_contains("ADR-024", "tm_nested_p3", md_text, f"{tm_n['net_sharpe']['mean']:+.4f} ± {tm_n['net_sharpe']['std']:.4f}")
    chk.check_prose_contains("ADR-024", "tm_nested_p4", md_text, f"P4 {tm_n4['net_sharpe']['mean']:+.4f}")
    chk.check_prose_contains("ADR-024", "tm_nested_to", md_text, f"TO = {tm_n['avg_one_way_turnover']['mean']:.4f}")
    chk.check_prose_contains("ADR-024", "tm_nested_dsr_bldp", md_text, f"DSR_BLdP = {tm_n['dsr_cross_bldp']:.3f}")
    chk.check_prose_contains("ADR-024", "tm_nested_dsr_corr", md_text, f"DSR_corr = {tm_n['dsr_cross_corr']:.3f}")
    chk.check_prose_contains("ADR-024", "tm_nested_prw", md_text, f"Joint p_RW = {tm_n['p_rw_joint']:.4f}")

    # PIT-300 intra-run DSR_corr
    pit_p = rw["v241_pit300_patchtst_msgca_s42"]["portfolios"]
    pit_g = rw["v241_pit300_garch_x"]["portfolios"]
    for strat in ("Port-3", "Port-4", "Port-5"):
        chk.check_prose_contains("ADR-024", f"pit_patchtst_{strat}_dsr_corr", md_text, f"`DSR_corr_intra = {pit_p[strat]['5bps']['dsr_corr_intra']:.3f}`")
        chk.check_prose_contains("ADR-024", f"pit_garchx_{strat}_dsr_corr", md_text, f"`DSR_corr_intra = {pit_g[strat]['5bps']['dsr_corr_intra']:.3f}`")

    return md_text


def verify_adr25(chk: Checker, h2h: dict[str, Any], pools: dict[str, Any]) -> None:
    md_text = ADR25_PATH.read_text(encoding="utf-8")
    tables = parse_md_tables(md_text)
    assert len(tables) == 5, f"Expected 5 tables in ADR-025, got {len(tables)}"

    # --- Table 1 (Stage 1 matched 3-seed c299 + OOD) ---
    t1 = tables[0]
    c299_dirs = [f"t06_s1_oos_c299_t3_t4_s{s}" for s in SEEDS_3]
    ood_dirs = [f"v242_s1_oos_ood53c1_5m_s{s}" for s in SEEDS_3]
    t1_map = {
        "Baseline PatchTST + MSGCA (matched 3-seed)": "patchtst_msgca",
        "T3: PatchTST + MSGCA-Surprise": "t3_msgca_surprise",
        "T4: PatchTST + Contagion + MSGCA": "t4_contagion_msgca",
    }
    before = chk.checked
    assert len(t1["rows"]) == len(t1_map)
    for row in t1["rows"]:
        label = strip_md(row[0])
        m = t1_map[label]
        chk.check("ADR-025", "Table 1", label, "Seeds", row[1], "3")
        chk.check("ADR-025", "Table 1", label, "c299 CalCRPS", row[2], f"{s1_mean(c299_dirs, m, 'cal_crps'):.5f}")
        chk.check("ADR-025", "Table 1", label, "c299 CalWQL", row[3], f"{s1_mean(c299_dirs, m, 'cal_wql'):.5f}")
        chk.check("ADR-025", "Table 1", label, "c299 FZ0_h1", row[4], f"{s1_mean(c299_dirs, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-025", "Table 1", label, "c299 Cov", row[5], fmt_pct2(s1_mean(c299_dirs, m, "cal_coverage")))
        chk.check("ADR-025", "Table 1", label, "c299 DQ_h1", row[6], fmt_pct1(s1_mean(c299_dirs, m, "left_dq_oos_pass_rate_h1")))
        chk.check("ADR-025", "Table 1", label, "OOD CalCRPS", row[7], f"{s1_mean(ood_dirs, m, 'cal_crps'):.5f}")
        chk.check("ADR-025", "Table 1", label, "OOD CalWQL", row[8], f"{s1_mean(ood_dirs, m, 'cal_wql'):.5f}")
        chk.check("ADR-025", "Table 1", label, "OOD FZ0_h1", row[9], f"{s1_mean(ood_dirs, m, 'cal_fz0_h1'):.4f}")
        chk.check("ADR-025", "Table 1", label, "OOD Cov", row[10], fmt_pct2(s1_mean(ood_dirs, m, "cal_coverage")))
    chk.tables_checked.append({"adr": "ADR-025", "table": "Table 1", "rows": len(t1["rows"]), "cells": chk.checked - before})

    # --- Table 2 (Survivor-299 4-way matrix, Pool M=27) ---
    t2 = tables[1]
    fam_map_c299 = {
        "PatchTST + MSGCA": "patchtst_msgca_3s",
        "PatchTST + MSGCA (5s)": "patchtst_msgca_5s",
        "TimeMixer + MSGCA": "timemixer_msgca_3s",
        "TimeMixer + MSGCA (5s)": "timemixer_msgca_5s",
        "T3: MSGCA-Surprise": "t3_msgca_surprise_3s",
        "r2_timexer_msgca (R2)": "r2_timexer_msgca_3s",
        "r2_d1native_patchtst (R2)": "r2_d1native_patchtst_msgca_3s",
        "GARCH-X": "garch_x",
    }
    before = chk.checked
    assert len(t2["rows"]) == 27
    for row in t2["rows"]:
        fam_label = strip_md(row[0])
        mode = strip_md(row[1])
        item = h2h["survivor_299"][fam_map_c299[fam_label]][mode]
        p3 = item["portfolios"]["Port-3"]["5bps"]
        p3_10 = item["portfolios"]["Port-3"]["10bps"]
        p4 = item["portfolios"]["Port-4"]["5bps"]
        vb = item["vs_base"]["Port-3"].get("5bps")
        rk = f"{fam_label} [{mode}]"
        chk.check("ADR-025", "Table 2", rk, "Seeds", row[2], str(item["n_seeds"]))
        chk.check("ADR-025", "Table 2", rk, "Port-3 SR5", row[3], fmt_sr(p3["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 2", rk, "Port-3 SR10", row[4], fmt_sr(p3_10["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 2", rk, "Port-3 TO", row[5], f"{p3['avg_one_way_turnover_mean']:.4f}")
        chk.check("ADR-025", "Table 2", rk, "TO (Δ%)", row[6], f"{p3['to_delta_pct_vs_base']:.1f}%" if mode == "base" else f"{p3['to_delta_pct_vs_base']:+.1f}%")
        chk.check("ADR-025", "Table 2", rk, "Port-3 MDD", row[7], fmt_pct2(p3["max_drawdown_mean"]))
        chk.check("ADR-025", "Table 2", rk, "Port-4 SR5", row[8], fmt_sr(p4["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 2", rk, "Port-4 MDD", row[9], fmt_pct2(p4["max_drawdown_mean"]))
        exp_vb = "—" if vb is None else fmt_sr_p(vb["delta_sharpe"], vb["p_two_sided"])
        chk.check("ADR-025", "Table 2", rk, "ΔSR vs Base (p_2s)", row[10], exp_vb)
        chk.check("ADR-025", "Table 2", rk, "DSR_BLdP (M=27)", row[11], f"{p3['dsr_cross_bldp_m27']:.3f}")
        chk.check("ADR-025", "Table 2", rk, "DSR_corr (C_27)", row[12], f"{p3['dsr_cross_corr_m27']:.3f}")
        chk.check("ADR-025", "Table 2", rk, "Joint p_RW (M=27)", row[13], f"{p3['p_rw_joint_m27']:.4f}")
    chk.tables_checked.append({"adr": "ADR-025", "table": "Table 2", "rows": len(t2["rows"]), "cells": chk.checked - before})

    # --- Table 2B (T1 s42 matched) ---
    t2b = tables[2]
    base_dir = "v241_s2_c299_patchtst_msgca_t1_rf_s42"
    base_to = float(s2_row(base_dir, "Port-3", 5.0)["avg_one_way_turnover"])
    t2b_map = {
        "Baseline PatchTST + MSGCA (s42)": base_dir,
        "T1 (Downside-ES only, s42)": "t06_s2_c299_t1_downside_es_patchtst_msgca_s42",
        "T1 (Asym Blend η=0.5, s42)": "t06_s2_c299_t1_blend_patchtst_msgca_s42",
    }
    before = chk.checked
    assert len(t2b["rows"]) == len(t2b_map)
    for row in t2b["rows"]:
        label = strip_md(row[0])
        rdir = t2b_map[label]
        p3_5 = s2_row(rdir, "Port-3", 5.0)
        p3_10 = s2_row(rdir, "Port-3", 10.0)
        p4_5 = s2_row(rdir, "Port-4", 5.0)
        to_pct = (float(p3_5["avg_one_way_turnover"]) - base_to) / base_to * 100.0
        chk.check("ADR-025", "Table 2B", label, "Port-3 SR5", row[1], fmt_sr(p3_5["net_sharpe"]))
        chk.check("ADR-025", "Table 2B", label, "Port-3 SR10", row[2], fmt_sr(p3_10["net_sharpe"]))
        chk.check("ADR-025", "Table 2B", label, "Port-3 TO", row[3], f"{p3_5['avg_one_way_turnover']:.4f}")
        chk.check("ADR-025", "Table 2B", label, "TO (Δ%)", row[4], "0.0%" if rdir == base_dir else f"{to_pct:+.1f}%")
        chk.check("ADR-025", "Table 2B", label, "Port-3 MDD", row[5], fmt_pct2(p3_5["max_drawdown"]))
        chk.check("ADR-025", "Table 2B", label, "Port-4 SR5", row[6], fmt_sr(p4_5["net_sharpe"]))
        chk.check("ADR-025", "Table 2B", label, "Port-4 MDD", row[7], fmt_pct2(p4_5["max_drawdown"]))
    chk.tables_checked.append({"adr": "ADR-025", "table": "Table 2B", "rows": len(t2b["rows"]), "cells": chk.checked - before})

    # --- Table 3 (OOD 5.3C-1 3-seed 4-way matrix, Pool M=24) ---
    t3 = tables[3]
    fam_map_ood = {
        "PatchTST + MSGCA": "patchtst_msgca_3s",
        "TimeMixer + MSGCA": "timemixer_msgca_3s",
        "PatchTST (no news)": "patchtst_none_3s",
        "T3: MSGCA-Surprise": "t3_3s",
        "T4: Contagion + MSGCA": "t4_3s",
        "GARCH-X": "garch_x",
    }
    before = chk.checked
    assert len(t3["rows"]) == 24
    for row in t3["rows"]:
        fam_label = strip_md(row[0])
        mode = strip_md(row[1])
        item = h2h["ood_53c1_3seed"][fam_map_ood[fam_label]][mode]
        p3 = item["portfolios"]["Port-3"]["5bps"]
        p3_10 = item["portfolios"]["Port-3"]["10bps"]
        p4 = item["portfolios"]["Port-4"]["5bps"]
        p4_10 = item["portfolios"]["Port-4"]["10bps"]
        vb3 = item["vs_base"]["Port-3"].get("5bps")
        vb4 = item["vs_base"]["Port-4"].get("5bps")
        rk = f"{fam_label} [{mode}]"
        chk.check("ADR-025", "Table 3", rk, "Seeds", row[2], str(item["n_seeds"]))
        chk.check("ADR-025", "Table 3", rk, "Port-3 SR5", row[3], fmt_sr(p3["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 3", rk, "Port-3 SR10", row[4], fmt_sr(p3_10["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 3", rk, "Port-3 TO", row[5], f"{p3['avg_one_way_turnover_mean']:.4f}")
        chk.check("ADR-025", "Table 3", rk, "TO (Δ%)", row[6], f"{p3['to_delta_pct_vs_base']:.1f}%" if mode == "base" else f"{p3['to_delta_pct_vs_base']:+.1f}%")
        chk.check("ADR-025", "Table 3", rk, "Port-3 MDD", row[7], fmt_pct2(p3["max_drawdown_mean"]))
        chk.check("ADR-025", "Table 3", rk, "Port-4 SR5", row[8], fmt_sr(p4["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 3", rk, "Port-4 SR10", row[9], fmt_sr(p4_10["net_sharpe_mean"]))
        chk.check("ADR-025", "Table 3", rk, "Port-4 MDD", row[10], fmt_pct2(p4["max_drawdown_mean"]))
        chk.check("ADR-025", "Table 3", rk, "P3 ΔSR vs Base (p_2s)", row[11], "—" if vb3 is None else fmt_sr_p(vb3["delta_sharpe"], vb3["p_two_sided"]))
        chk.check("ADR-025", "Table 3", rk, "P4 ΔSR vs Base (p_2s)", row[12], "—" if vb4 is None else fmt_sr_p(vb4["delta_sharpe"], vb4["p_two_sided"]))
        chk.check("ADR-025", "Table 3", rk, "DSR_BLdP (P3)", row[13], f"{p3['dsr_cross_bldp']:.3f}")
        chk.check("ADR-025", "Table 3", rk, "DSR_corr (P3)", row[14], f"{p3['dsr_cross_corr']:.3f}")
        chk.check("ADR-025", "Table 3", rk, "DSR_BLdP (P4)", row[15], f"{p4['dsr_cross_bldp']:.3f}")
        chk.check("ADR-025", "Table 3", rk, "DSR_corr (P4)", row[16], f"{p4['dsr_cross_corr']:.3f}")
    chk.tables_checked.append({"adr": "ADR-025", "table": "Table 3", "rows": len(t3["rows"]), "cells": chk.checked - before})

    # --- Inline prose assertions for ADR-025 ---
    p27 = pools["c299_adr025_p3"]
    chk.check_prose_absent("ADR-025", "no_old_pareto_tail", md_text, "pareto_tail = True")
    chk.check_prose_contains("ADR-025", "pool_m27_s_cross", md_text, f"s_cross_ann = {p27['s_cross_ann']:.4f}")
    chk.check_prose_contains("ADR-025", "pool_m27_sr0_bldp", md_text, f"SR0_BLdP_ann = {p27['sr0_bldp_ann']:+.4f}")
    chk.check_prose_contains("ADR-025", "pool_m27_sr0_corr", md_text, f"SR0_corr_ann = {p27['sr0_corr_ann']:+.4f}")
    for cite in ("Glasserman & Mamaysky", "Gârleanu & Pedersen", "Fleming", "Elmachtoub & Grigas", "Tetlock 2011"):
        chk.check_prose_contains("ADR-025", f"cocite_{cite}", md_text, cite)


def main() -> None:
    summary = load_json(RUNS / "v242_ensemble_romano_wolf_summary.json")
    rw = summary["groups"]
    pools = summary["cross_family_pools"]
    h2h = load_json(RUNS / "t06_v242_head_to_head_lw_tests.json")

    chk = Checker()
    verify_adr24(chk, rw, pools)
    verify_adr25(chk, h2h, pools)

    report = {
        "schema_version": "v2.4.2-wave-d-r0-parity",
        "total_cells_checked": chk.checked,
        "total_prose_checks": chk.prose_checked,
        "total_discrepancies": len(chk.mismatches),
        "tables_checked": chk.tables_checked,
        "mismatches": chk.mismatches,
        "status": "PASS" if len(chk.mismatches) == 0 else "FAIL",
    }
    out_path = RUNS / "v242_adr_parity_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"ADR float-parity audit: {chk.checked} table cells + {chk.prose_checked} prose checks "
        f"across {len(chk.tables_checked)} numeric tables, {len(chk.mismatches)} discrepancies."
    )
    for t in chk.tables_checked:
        print(f"  {t['adr']} {t['table']:10s}: {t['rows']:2d} rows, {t['cells']:3d} cells")
    if chk.mismatches:
        print("MISMATCHES:")
        for m in chk.mismatches[:20]:
            print(" ", m)
        sys.exit(1)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
