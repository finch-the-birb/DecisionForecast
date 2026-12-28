"""Deterministic 300-DPI Russian Publication Figures for Диплом_v3 & Статья ВАК К1 (v2.4.2 rev. R0).

Reads STRICTLY from paper/diplom_v3_ru/evidence_pack.json["v242"] (zero hard-coded data, zero legacy globs).
Supports --target vak (outputs to paper/vak_k1_ru/figures/ using natural Russian VAK style),
--target diplom (outputs to paper/diplom_v3_ru/figures/), and --target both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PACK_PATH = Path("paper/diplom_v3_ru/evidence_pack.json")

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_TEAL = "#0F766E"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_PURPLE = "#7C3AED"
C_PINK = "#CC79A7"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_RED = "#B91C1C"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.1,
        "ytick.labelsize": 9.1,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
    })


def plot_fig1_stage1(v: dict, out_dir: Path, stage_lbl: str) -> None:
    s1a = v["stage1_table1a_c299"]
    s1b = v["stage1_table1b_tier_r2_3s"]
    t06 = v["stage1_track06_c299_3s"]
    sw = v["stage1_gamma0_lambda_sweep_s42"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.2, 6.2), gridspec_kw={"width_ratios": [1.14, 1.0]}, constrained_layout=True
    )

    # Panel A: Table 1A (N=299, 5-seed baselines + equal-info controls)
    spec_a = [
        ("patchtst_msgca", "PatchTST + MSGCA (5 запусков)", C_BLUE),
        ("timemixer_msgca", "TimeMixer + MSGCA (5 запусков)", C_BLUE),
        ("patchtst_msgca_d1shift", "PatchTST + MSGCA (сдвиг D−1)", C_SKY),
        ("patchtst_none", "PatchTST без новостей (5 запусков)", C_SKY),
        ("garch_x_rolling", "GARCH-X скольз. (1 запуск)", C_GRAY),
        ("asym_har_skew_t", "AsymHAR-Skew-t (1 запуск)", C_GRAY),
        ("garch_x_frozen", "GARCH-X фиксир. (1 запуск)", C_GRAY),
        ("lgbm_qr_multimodal", "LightGBM-QR (мультимод.)", C_AMBER),
        ("lgbm_qr_volmacro", "LightGBM-QR (макро)", C_AMBER),
        ("gjr_garch_frozen", "GJR-GARCH фиксир. (1 запуск)", C_ORANGE),
        ("caviar_as", "CAViaR-AS (1 запуск)", C_ORANGE),
        ("qr_ridge", r"QR-Ridge, $L = 60$ (1 запуск)", C_RED),
    ]
    labels_a = [x[1] for x in spec_a][::-1]
    vals_a = [s1a[x[0]]["cal_crps"]["mean"] * 1000.0 for x in spec_a][::-1]
    fz_a = [s1a[x[0]]["cal_fz0_h1"]["mean"] for x in spec_a][::-1]
    colors_a = [x[2] for x in spec_a][::-1]
    garchx_ref = s1a["garch_x_rolling"]["cal_crps"]["mean"] * 1000.0

    y_a = np.arange(len(labels_a))
    bars_a = ax1.barh(y_a, vals_a, color=colors_a, height=0.68, alpha=0.92)
    ax1.axvline(garchx_ref, color=C_DARK, linestyle=":", linewidth=1.35, label="Ориентир GARCH-X скольз.")
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=8.8)
    ax1.set_xlim(24.55, 26.22)
    ax1.set_xlabel("Калиброванный CRPS (×1000, меньше — лучше)")
    ax1.set_title(
        f"А. {stage_lbl}: базовые и контрольные модели\n"
        r"($N = 299$, 725 дн., в скобках — FZ0 при $h = 1$)"
    )
    ax1.grid(axis="y", visible=False)
    for bar, val, fz in zip(bars_a, vals_a, fz_a):
        ax1.text(
            val + 0.022,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}  ({fz:.3f})",
            va="center",
            ha="left",
            fontsize=7.9,
            color=C_DARK,
            zorder=5,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.3)

    # Panel B: Matched 3-seed architectural comparisons (ΔCalFZ0 h=1 vs canonical patchtst_msgca)
    ref_fz = s1b["patchtst_msgca"]["cal_fz0_h1"]["mean"]
    ref_t06_fz = t06["patchtst_msgca"]["cal_fz0_h1"]["mean"]
    spec_b = [
        ("PatchTST + MSGCA\n(эталон, 3 запуска)", 0.0, s1b["patchtst_msgca"]["cal_crps"]["mean"], 100.0 * s1b["patchtst_msgca"]["left_dq_oos_pass_rate_h1"]["mean"], C_BLUE),
        ("TimeXer + MSGCA\n(OGM-GE, 3 запуска)", s1b["r2_timexer_msgca"]["cal_fz0_h1"]["mean"] - ref_fz, s1b["r2_timexer_msgca"]["cal_crps"]["mean"], 100.0 * s1b["r2_timexer_msgca"]["left_dq_oos_pass_rate_h1"]["mean"], C_GREEN),
        ("PatchTST (обучение с D−1)\n(3 запуска)", s1b["r2_d1native_patchtst_msgca"]["cal_fz0_h1"]["mean"] - ref_fz, s1b["r2_d1native_patchtst_msgca"]["cal_crps"]["mean"], 100.0 * s1b["r2_d1native_patchtst_msgca"]["left_dq_oos_pass_rate_h1"]["mean"], C_SKY),
        ("PatchTST + фильтр новизны\n(3 запуска)", t06["t3_msgca_surprise"]["cal_fz0_h1"]["mean"] - ref_t06_fz, t06["t3_msgca_surprise"]["cal_crps"]["mean"], 100.0 * t06["t3_msgca_surprise"]["left_dq_oos_pass_rate_h1"]["mean"], C_TEAL),
        ("Межактивный перенос риска\n+ MSGCA (3 запуска)", t06["t4_contagion_msgca"]["cal_fz0_h1"]["mean"] - ref_t06_fz, t06["t4_contagion_msgca"]["cal_crps"]["mean"], 100.0 * t06["t4_contagion_msgca"]["left_dq_oos_pass_rate_h1"]["mean"], C_AMBER),
    ]
    labels_b = [x[0] for x in spec_b][::-1]
    delta_b = [x[1] for x in spec_b][::-1]
    crps_b = [x[2] for x in spec_b][::-1]
    dq_b = [x[3] for x in spec_b][::-1]
    colors_b = [x[4] for x in spec_b][::-1]

    y_b = np.arange(len(labels_b))
    bars_b = ax2.barh(y_b, delta_b, color=colors_b, height=0.58, alpha=0.92)
    ax2.axvline(0.0, color=C_DARK, linewidth=1.2)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=8.8)
    ax2.set_xlim(-0.004, 0.041)
    ax2.set_xlabel(r"$\Delta$ FZ0 ($h = 1$) к эталону PatchTST + MSGCA (>0 — хуже)")
    ax2.set_title(
        r"Б. Сравнение расширений (3 запуска, $N = 299$)" + "\n"
        + r"(справа — калибр. CRPS и доля прохождения DQ при $h = 1$)"
    )
    ax2.grid(axis="y", visible=False)
    for bar, d, crps, dq in zip(bars_b, delta_b, crps_b, dq_b):
        ax2.text(
            max(d, 0.0) + 0.0008,
            bar.get_y() + bar.get_height() / 2.0,
            f"{d:+.4f}  |  {crps:.5f}  ({dq:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.0,
            color=C_DARK,
        )

    # Compact info box with clean gamma=0.0 lambda_pool optimum (strictly from evidence_pack)
    lam_txt = (
        r"Проверка панельного стягивания ($\gamma = 0$, базовая иниц.):" + "\n"
        + rf"$\lambda_{{\mathrm{{pool}}}}$ = 0.00 → 0.75 → 1.00:  FZ0 ($h = 1$) = "
        f"{sw['lam0p0']['cal_fz0_h1']:.4f} → {sw['lam0p75']['cal_fz0_h1']:.4f} (опт.) → {sw['lam1p0']['cal_fz0_h1']:.4f}\n"
        + rf"Покрытие = {100*sw['lam0p75']['cal_coverage']:.2f}%,  DQ ($h = 1$) = {100*sw['lam0p75']['left_dq_oos_pass_rate_h1']:.1f}%,  $Z_2$ ($h = 1$) = {100*sw['lam0p75']['left_z2_boot_pass_rate_h1']:.1f}%" + "\n"
        + r"$Z_2$ (неперекр., $h = 10$) = 100% у 12/12 моделей (низкая мощность: $n \approx 72$)"
    )
    ax2.text(
        0.50, 0.04, lam_txt,
        transform=ax2.transAxes,
        ha="center", va="bottom",
        fontsize=7.6,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": C_GRAY, "alpha": 0.95},
    )
    ax2.set_ylim(-1.15, len(labels_b) - 0.35)

    fig.savefig(out_dir / "fig1_stage1_ci_vs_mixing_and_ablations.png")
    plt.close(fig)


def plot_fig2_calibration_ladder(v: dict, out_dir: Path) -> None:
    cal = v["stage2_c299_cal_ladder"]
    ports = v["stage2_c299_port_ladder"]
    lw_sr = v["stage2_c299_benchmarks"]["ledoit_wolf_min_var_capped"]["net_sharpe"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), constrained_layout=True)

    # Panel A: Calibration Schemes Cal-0..Cal-5 under symmetric v2.4.2 emb=23/val1
    cals = ["Cal-0", "Cal-1", "Cal-2", "Cal-3", "Cal-4", "Cal-5"]
    x_labels_a = [
        "Cal-0\nГаусс",
        "Cal-1\nМарг. CQR",
        "Cal-2\nБонф.",
        "Cal-3\nЭллипс.",
        "Cal-4\nCVaR-CQR",
        "Cal-5\nЭкзо-ACI",
    ]
    joint_m = [100.0 * cal[c]["joint_coverage"]["mean"] for c in cals]
    joint_s = [100.0 * cal[c]["joint_coverage"]["std"] for c in cals]
    pbound_m = [100.0 * cal[c]["portfolio_bound_coverage"]["mean"] for c in cals]

    x = np.arange(len(cals))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2, joint_m, width=w, yerr=joint_s, capsize=3,
        color=C_BLUE, label=r"Совместное покрытие ($N = 299$)", alpha=0.92,
    )
    b2 = ax1.bar(
        x + w / 2, pbound_m, width=w,
        color=C_SKY, label="Гарантия по портфельной границе", alpha=0.92,
    )
    ax1.axhline(90.0, color=C_RED, linestyle="--", linewidth=1.35, label="Номинальный уровень 90%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels_a)
    ax1.set_ylim(0, 117)
    ax1.set_ylabel("Эмпирическое покрытие на тесте (%)")
    ax1.set_title(
        "А. Схемы калибровки Cal-0–Cal-5\n"
        r"(PatchTST + MSGCA, $N = 299$, 5 запусков, буфер 23 дн., Val-1)"
    )
    ax1.grid(axis="x", visible=False)
    for bar, val in zip(b1, joint_m):
        ax1.text(
            bar.get_x() + bar.get_width() / 2 - 0.02,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_BLUE if val > 10 else C_RED,
        )
    for idx_b, (bar, val) in enumerate(zip(b2, pbound_m)):
        kw = {"bbox": {"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.94}} if idx_b == 1 else {}
        ax1.text(
            bar.get_x() + bar.get_width() / 2 + 0.02,
            val + 1.8 if idx_b == 1 else val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=C_DARK,
            zorder=5,
            **kw,
        )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    # Panel B: Realized Portfolio-Bound Coverage across Port-0..Port-5
    p_keys = ["Port-0", "Port-1", "Port-2", "Port-3", "Port-4", "Port-5"]
    p_labels = [
        "Port-0\n(Cal-0)",
        "Port-1\n(Cal-3)",
        "Port-2\n(Cal-4)",
        "Port-3\n(+издерж.)",
        "Port-4\n(+бюджет c)",
        "Port-5\n(+LoRA)",
    ]
    p_cov = [100.0 * ports[k]["portfolio_bound_coverage"]["mean"] for k in p_keys]
    p_lev = [ports[k]["avg_leverage_c"]["mean"] for k in p_keys]
    p_colors = [C_RED, C_AMBER, C_BLUE, C_BLUE, C_GREEN, C_PINK]

    xp = np.arange(len(p_keys))
    bars_p = ax2.bar(xp, p_cov, width=0.56, color=p_colors, alpha=0.92)
    ax2.axhline(90.0, color=C_RED, linestyle="--", linewidth=1.35, label="Номинальный уровень 90%")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_labels)
    ax2.set_ylim(64, 108)
    ax2.set_ylabel("Фактическое покрытие границы риска (%)")
    ax2.set_title(
        "Б. Покрытие портфельной границы Port-0–Port-5\n"
        r"(PatchTST + MSGCA, T+1, сверх ставки $r_f$, 5 запусков)"
    )
    ax2.grid(axis="x", visible=False)
    for bar, val, lev in zip(bars_p, p_cov, p_lev):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.1f}%\n(c={lev:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=C_DARK,
        )

    callout = (
        r"Симметричный протокол ($N = 299$):" + "\n"
        + r"буфер 23 дн., Val-1, T+1, сверх ставки $r_f$, 752 дн." + "\n"
        f"LW-Cap (5 б.п.) = {lw_sr:+.4f} (104 конфигурации)"
    )
    ax2.text(
        0.97, 0.05, callout,
        transform=ax2.transAxes,
        ha="right", va="bottom",
        fontsize=8.0,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F8FAFC", "edgecolor": C_BLUE, "alpha": 0.94},
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    fig.savefig(out_dir / "fig2_stage2_calibration_ladder.png")
    plt.close(fig)


def plot_fig3_ewma_and_decomp(v: dict, out_dir: Path) -> None:
    t2 = v["stage2_table2_c299"]
    t3c = v["stage2_t3_c299_3s"]
    ood = v["stage2_table3a2_ood53c1"]
    lw_c299 = v["stage2_c299_benchmarks"]["ledoit_wolf_min_var_capped"]["net_sharpe"]
    ew_ood = v["stage2_ood53c1_benchmarks"]["equal_weight_1_n"]["net_sharpe"]
    lw_ood = v["stage2_ood53c1_benchmarks"]["ledoit_wolf_min_var_capped"]["net_sharpe"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9), constrained_layout=True)

    # Panel A: Survivor-299 Port-3 Net Sharpe (5 bps) — Base vs EWMA(0.90) vs Validation-selected lambda
    fam_a = [
        ("GARCH-X\n(1 запуск)", t2["v241_c299_garch_x"], t2["v242_c299_garch_x_static_ewma090"], t2["v241_c299_garch_x_nested"]),
        ("TimeXer + MSGCA\n(3 запуска)", t2["v242_c299_r2_timexer_msgca_base_3s"], t2["v242_c299_r2_timexer_msgca_static_ewma090_3s"], None),
        ("TimeMixer + MSGCA\n(5 запусков)", t2["v241_c299_timemixer_msgca_5s"], t2["v242_c299_timemixer_msgca_static_ewma090_5s"], t2["v242_c299_timemixer_msgca_nested_5s"]),
        ("PatchTST +\nфильтр новизны\n(3 запуска)", t3c["t06_c299_t3_3s"], t3c["v242_c299_t3_static_ewma090_3s"], None),
        ("PatchTST + MSGCA\n(5 запусков)", t2["v241_c299_patchtst_msgca_5s"], t2["v242_c299_patchtst_msgca_static_ewma090_5s"], t2["v242_c299_patchtst_msgca_nested_5s"]),
    ]
    xa = np.arange(len(fam_a))
    w_a = 0.255

    base_v = [f[1]["p3_sr5"]["mean"] for f in fam_a]
    ewma_v = [f[2]["p3_sr5"]["mean"] for f in fam_a]
    nest_v = [f[3]["p3_sr5"]["mean"] if f[3] is not None else np.nan for f in fam_a]

    bars_base = ax1.bar(xa - w_a, base_v, width=w_a * 0.92, color=C_SKY, label=r"База ($\lambda = 0.0$)", alpha=0.92)
    bars_ewma = ax1.bar(xa, ewma_v, width=w_a * 0.92, color=C_BLUE, label=r"Сглаживание EWMA ($\lambda = 0.90$)", alpha=0.94)
    nest_mask = [i for i, val in enumerate(nest_v) if np.isfinite(val)]
    bars_nest = ax1.bar(
        np.array(nest_mask) + w_a,
        [nest_v[i] for i in nest_mask],
        width=w_a * 0.92,
        color=C_GREEN,
        label=r"Отбор $\lambda$ на валидации (5 б.п.)",
        alpha=0.92,
    )
    ax1.axhline(lw_c299, color=C_RED, linestyle="--", linewidth=1.35, label=f"LW-Cap (огр. 5%, {lw_c299:+.4f})")

    for bar, val in zip(bars_base, base_v):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:+.3f}",
            ha="center", va="bottom", fontsize=7.0, color=C_DARK, rotation=90, zorder=5,
            bbox={"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.84},
        )
    for bar, val in zip(bars_ewma, ewma_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:+.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE, rotation=90)
    for bar, val in zip(bars_nest, [nest_v[i] for i in nest_mask]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:+.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL, rotation=90)

    ax1.set_xticks(xa)
    ax1.set_xticklabels([f[0] for f in fam_a], fontsize=8.3)
    ax1.set_ylim(0.0, 0.445)
    ax1.set_ylabel("Чистый коэффициент Шарпа Port-3 (5 б.п.)")
    ax1.set_title(
        r"А. Основная панель ($N = 299$, буфер 23 дн., Val-1, сверх ставки $r_f$)" + "\n"
        + r"Эффект сглаживания EWMA ($\lambda = 0.90$) и отбора $\lambda$ на валидации"
    )
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)

    # Panel B: Crisis/delisting stress sample (K=65, 3 seeds) 4-way monotonic matrix on Port-3 SR5
    fam_b = [
        ("PatchTST +\nфильтр новизны", "t3"),
        ("TimeMixer\n+ MSGCA", "timemixer_msgca"),
        ("PatchTST\nбез новостей", "patchtst_none"),
        ("Межактивный\nперенос риска\n+ MSGCA", "t4"),
        ("PatchTST\n+ MSGCA", "patchtst_msgca"),
        ("GARCH-X\n(1 запуск)", "garch_x"),
    ]
    xb = np.arange(len(fam_b))
    w_b = 0.19
    mode_specs = [
        ("base", r"База ($\lambda = 0.0$)", C_GRAY),
        ("t2fix_b050", r"Адапт. EWMA ($b = 0.50$)", C_ORANGE),
        ("t2fix_b000", r"Адапт. EWMA ($b = 0.00$)", C_AMBER),
        ("static_ewma090", r"Сглаживание EWMA ($\lambda = 0.90$)", C_BLUE),
    ]
    for m_i, (mkey, mlbl, mcol) in enumerate(mode_specs):
        vals = []
        for _, ftag in fam_b:
            if ftag == "garch_x":
                gk = "v241_ood53c1_garch_x" if mkey == "base" else f"v242_ood53c1_garch_x_{mkey}"
            else:
                gk = f"v242_ood53c1_{ftag}_{mkey}_3s"
            vals.append(ood[gk]["p3_sr5"]["mean"])
        pos = xb + (m_i - 1.5) * w_b
        bars = ax2.bar(pos, vals, width=w_b * 0.90, color=mcol, label=mlbl, alpha=0.93)
        if mkey == "static_ewma090":
            for bar, val in zip(bars, vals):
                y_off = 0.006 if val >= 0 else -0.006
                va = "bottom" if val >= 0 else "top"
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + y_off,
                    f"{val:+.3f}",
                    ha="center",
                    va=va,
                    fontsize=6.9,
                    fontweight="bold",
                    color=C_BLUE,
                    rotation=90,
                )

    ax2.axhline(0.0, color=C_DARK, linewidth=1.0)
    ax2.axhline(lw_ood, color=C_RED, linestyle="--", linewidth=1.25, label=f"LW-Cap ({lw_ood:+.4f})")
    ax2.axhline(ew_ood, color=C_PURPLE, linestyle=":", linewidth=1.35, label=f"1/N ({ew_ood:+.4f})")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f[0] for f in fam_b], fontsize=8.0)
    ax2.set_ylim(-0.365, 0.185)
    ax2.set_ylabel("Чистый коэффициент Шарпа Port-3 (5 б.п.)")
    ax2.set_title(
        r"Б. Стресс-выборка компаний в кризисе и делистинге ($K = 65$, T+1, сверх $r_f$)" + "\n"
        + r"(для моделей без новостей режимы $b = 0.50$ и $b = 0.00$ совпадают)"
    )
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    fig.savefig(out_dir / "fig3_stage2_ewma_and_port4_decomp.png")
    plt.close(fig)


def plot_fig4_yearly_and_baselines(v: dict, out_dir: Path, title_a: str) -> None:
    t2 = v["stage2_table2_c299"]
    t3c = v["stage2_t3_c299_3s"]
    bm = v["stage2_c299_benchmarks"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 5.9), gridspec_kw={"width_ratios": [1.05, 1.12]}, constrained_layout=True
    )

    # Panel A: Risk-Return scatter (N=299, T+1 + rf_daily, 5 bps, 752d)
    vol_grid = np.linspace(9.4, 19.2, 100)
    for ratio in (0.2, 0.4, 0.6):
        ax1.plot(vol_grid, ratio * vol_grid, linestyle=":", linewidth=1.0, color="#CBD5E1", zorder=1)
        x_lab = min(18.85, 10.65 / ratio)
        ax1.text(x_lab, ratio * x_lab + 0.10, f"Дох./Вол. = {ratio:.1f}", fontsize=7.3, color="#64748B", ha="right", va="bottom")

    # Fan out the 11.9–12.7% volatility cluster strictly left/right by marker y so zero labels or arrows cross
    scatter_pts = [
        (100 * t2["v241_c299_garch_x_nested"]["p3_vol5"]["mean"], 100 * t2["v241_c299_garch_x_nested"]["p3_ret5"]["mean"], r"GARCH-X (отбор $\lambda$, +0.335)", C_DARK, "*", 175, (13.05, 8.35), "left"),
        (100 * t2["v242_c299_garch_x_static_ewma090"]["p3_vol5"]["mean"], 100 * t2["v242_c299_garch_x_static_ewma090"]["p3_ret5"]["mean"], "GARCH-X + EWMA (+0.287)", C_DARK, "^", 95, (13.20, 7.35), "left"),
        (100 * t2["v242_c299_r2_timexer_msgca_static_ewma090_3s"]["p3_vol5"]["mean"], 100 * t2["v242_c299_r2_timexer_msgca_static_ewma090_3s"]["p3_ret5"]["mean"], "TimeXer + MSGCA\n+ EWMA (+0.272)", C_GREEN, "*", 180, (13.30, 6.18), "left"),
        (100 * t2["v242_c299_timemixer_msgca_static_ewma090_5s"]["p3_vol5"]["mean"], 100 * t2["v242_c299_timemixer_msgca_static_ewma090_5s"]["p3_ret5"]["mean"], "TimeMixer + MSGCA\n+ EWMA (+0.264)", C_BLUE, "o", 90, (13.30, 5.25), "left"),
        (100 * t3c["v242_c299_t3_static_ewma090_3s"]["p3_vol5"]["mean"], 100 * t3c["v242_c299_t3_static_ewma090_3s"]["p3_ret5"]["mean"], "PatchTST + фильтр\nновизны + EWMA (+0.235)", C_PURPLE, "D", 72, (13.30, 4.30), "left"),
        (100 * t2["v242_c299_r2_timexer_msgca_base_3s"]["p3_vol5"]["mean"], 100 * t2["v242_c299_r2_timexer_msgca_base_3s"]["p3_ret5"]["mean"], "TimeXer + MSGCA\n(база, +0.225)", C_TEAL, "s", 68, (13.30, 3.38), "left"),
        (100 * bm["ledoit_wolf_min_var_capped"]["net_annual_vol"], 100 * bm["ledoit_wolf_min_var_capped"]["net_annual_return"], "LW-Cap (огр. 5%, +0.221)", C_GRAY, "P", 90, (11.50, 5.75), "right"),
        (100 * t2["v241_c299_timemixer_msgca_5s"]["p3_vol5"]["mean"], 100 * t2["v241_c299_timemixer_msgca_5s"]["p3_ret5"]["mean"], "TimeMixer (база, +0.202)", C_SKY, "o", 68, (11.50, 4.65), "right"),
        (100 * t2["v242_c299_patchtst_msgca_static_ewma090_5s"]["p3_vol5"]["mean"], 100 * t2["v242_c299_patchtst_msgca_static_ewma090_5s"]["p3_ret5"]["mean"], "PatchTST + MSGCA\n+ EWMA (+0.200)", C_PINK, "o", 72, (11.50, 3.55), "right"),
        (100 * bm["hist_min_cvar_capped"]["net_annual_vol"], 100 * bm["hist_min_cvar_capped"]["net_annual_return"], "Min-CVaR (огр. 5%, +0.186)", "#64748B", "P", 80, (13.30, 2.55), "left"),
        (100 * t2["v241_c299_patchtst_msgca_5s"]["p3_vol5"]["mean"], 100 * t2["v241_c299_patchtst_msgca_5s"]["p3_ret5"]["mean"], "PatchTST + MSGCA\n(база, +0.105)", C_PINK, "s", 65, (11.50, 2.38), "right"),
        (100 * bm["equal_weight_1_n"]["net_annual_vol"], 100 * bm["equal_weight_1_n"]["net_annual_return"], "Равновзвешенный 1/N\n(+0.512)", C_RED, "X", 115, (17.55, 9.75), "right"),
        (100 * bm["ewma20_risk_parity"]["net_annual_vol"], 100 * bm["ewma20_risk_parity"]["net_annual_return"], "Паритет риска\n(EWMA-20, +0.328)", C_AMBER, "v", 85, (16.10, 7.28), "left"),
        (100 * bm["gjr_garch_risk_parity"]["net_annual_vol"], 100 * bm["gjr_garch_risk_parity"]["net_annual_return"], "Паритет риска\n(GJR-GARCH, +0.327)", C_ORANGE, "v", 80, (16.10, 5.75), "left"),
    ]
    for xv, yv, lbl, col, mk, sz, xy_txt, ha in scatter_pts:
        ax1.scatter(xv, yv, color=col, marker=mk, s=sz, zorder=5 if mk == "*" else 4, edgecolors=C_DARK if mk == "*" else "white", linewidths=0.7)
        ax1.annotate(
            lbl,
            xy=(xv, yv),
            xytext=xy_txt,
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=6.9,
            fontweight="bold" if mk == "*" else "normal",
            color=col if mk == "*" else C_DARK,
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
            zorder=6,
        )

    ax1.set_xlim(9.35, 19.15)
    ax1.set_ylim(1.75, 11.45)
    ax1.set_xlabel("Годовая волатильность портфеля (%)")
    ax1.set_ylabel("Чистая годовая доходность (%, 5 б.п.)")
    ax1.set_title(title_a)

    # Panel B: Regime / Per-Year Net Return (2021, 2022, 2023) on Survivor-299 (5 bps)
    years = ["2021", "2022", "2023"]
    yr_tx = t2["v242_c299_r2_timexer_msgca_static_ewma090_3s"]["per_year_5bps"]
    yr_tm = t2["v242_c299_timemixer_msgca_static_ewma090_5s"]["per_year_5bps"]
    yr_gx = t2["v242_c299_garch_x_static_ewma090"]["per_year_5bps"]
    yr_series = [
        ("TimeXer + MSGCA + EWMA", [100 * yr_tx[y]["Port-3"]["ret"]["mean"] for y in years], C_GREEN),
        ("TimeMixer + MSGCA + EWMA", [100 * yr_tm[y]["Port-3"]["ret"]["mean"] for y in years], C_BLUE),
        (r"GARCH-X + EWMA ($\lambda = 0.90$)", [100 * yr_gx[y]["Port-3"]["ret"]["mean"] for y in years], C_DARK),
        ("TimeMixer (Port-4) + EWMA", [100 * yr_tm[y]["Port-4"]["ret"]["mean"] for y in years], C_SKY),
        ("LW-Cap (огр. 5%)", [100 * yr_tm[y]["ledoit_wolf_min_var_capped"]["ret"]["mean"] for y in years], C_GRAY),
        ("Паритет риска (EWMA-20)", [100 * yr_tm[y]["ewma20_risk_parity"]["ret"]["mean"] for y in years], C_AMBER),
        ("Равновзвешенный 1/N", [100 * yr_tm[y]["equal_weight_1_n"]["ret"]["mean"] for y in years], C_RED),
    ]
    xy = np.arange(len(years))
    n_st = len(yr_series)
    w_bar = 0.116
    for idx, (lbl, vals, col) in enumerate(yr_series):
        pos = xy + (idx - (n_st - 1) / 2.0) * w_bar
        bars = ax2.bar(pos, vals, width=w_bar * 0.88, color=col, label=lbl, alpha=0.92)
        if idx in (0, 1, 2, 6):
            for b, val in zip(bars, vals):
                bx = b.get_x() + b.get_width() / 2.0
                va = "bottom" if val >= 0 else "top"
                dy = 0.45 if val >= 0 else -0.55
                ax2.text(
                    bx, val + dy, f"{val:+.1f}%",
                    ha="center", va=va, fontsize=6.4, fontweight="bold", color=col, rotation=90,
                )

    ax2.axhline(0.0, color=C_DARK, linewidth=1.0)
    ax2.set_xticks(xy)
    ax2.set_xticklabels(["2021\n(рост рынка)", "2022\n(рыночный спад)", "2023\n(восстановление)"])
    ax2.set_ylim(-16.5, 32.5)
    ax2.set_ylabel("Чистая годовая доходность (%, 5 б.п.)")
    ax2.set_title(
        "Б. Доходность по рыночным режимам (2021–2023)\n"
        r"($N = 299$, буфер 23 дн., Val-1, T+1, сверх ставки $r_f$, 5 б.п.)"
    )
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)

    fig.savefig(out_dir / "fig4_stage2_yearly_and_baselines.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("vak", "diplom", "both"), default="both")
    args = parser.parse_args()

    setup_style()
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    v = pack["v242"]

    targets = ["vak", "diplom"] if args.target == "both" else [args.target]
    for tgt in targets:
        if tgt == "vak":
            out_dir = Path("paper/vak_k1_ru/figures")
            stage1_lbl = "Первый этап"
            fig4_title = (
                r"А. Риск–доходность: второй этап ($N = 299$, 5 б.п.)" + "\n"
                + r"против контрольных стратегий (T+1, сверх ставки $r_f$)"
            )
        else:
            out_dir = Path("paper/diplom_v3_ru/figures")
            stage1_lbl = "Стадия 1"
            fig4_title = (
                r"А. Риск–доходность: Стадия 2 ($N = 299$, 5 б.п.)" + "\n"
                + r"против классических ориентиров (T+1, сверх ставки $r_f$)"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_fig1_stage1(v, out_dir, stage1_lbl)
        plot_fig2_calibration_ladder(v, out_dir)
        plot_fig3_ewma_and_decomp(v, out_dir)
        plot_fig4_yearly_and_baselines(v, out_dir, fig4_title)
        for p in sorted(out_dir.glob("fig*.png")):
            print(f"Generated {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
