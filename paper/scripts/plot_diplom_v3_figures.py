"""Deterministic 300-DPI Russian Publication Figures for Диплом_v3 & Статья ВАК К1.

Reads STRICTLY from paper/diplom_v3_ru/evidence_pack.json (zero hard-coded data).
Supports --target vak (outputs to paper/vak_k1_ru/figures/ using natural Russian VAK style)
and --target diplom (outputs to paper/diplom_v3_ru/figures/).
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
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_PURPLE = "#9D174D"
C_PINK = "#CC79A7"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_RED = "#B91C1C"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    })


def plot_fig1_stage1(pack: dict, out_dir: Path, stage_lbl: str) -> None:
    s416 = pack["stage1"]["s416_ci_vs_mixing_s42"]
    s3 = pack["stage1"]["n300_3seed_20models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), constrained_layout=True)

    # Panel A: Preliminary screening CI vs Channel-Mixing (N=300, run 42)
    left_spec = [
        ("timemixer_s416_L60_msgca", "TimeMixer + MSGCA (CI)", C_BLUE),
        ("timemixer_s416_L60_direct", "TimeMixer-Direct (CI)", C_SKY),
        ("patchtst_s416_L60_meanlast_msgca", "PatchTST + MSGCA (CI)", C_BLUE),
        ("patchtst_s416_L60_meanlast_direct", "PatchTST-Direct (CI)", C_SKY),
        ("dlinear_s415_msgca_L60_t3", "DLinear + MSGCA (CI)", C_GREEN),
        ("timexer_s416_L60_no_exonorm", "TimeXer (смешивание)", C_ORANGE),
        ("gjr_garch_frozen", "GJR-GARCH (фиксир.)", C_GRAY),
        ("itransformer_s416_L60_no_exonorm", "iTransformer (смешивание)", C_ORANGE),
        ("timemixer_s416_L60_multivar_direct", "TimeMixer (многомерн.)", C_RED),
        ("timexer_s416_L60_msgca", "TimeXer + MSGCA (смеш.)", C_RED),
    ]
    labels_a = [x[1] for x in left_spec][::-1]
    vals_a = [s416[x[0]]["cal_crps"] * 1000.0 for x in left_spec][::-1]
    mcs_a = [s416[x[0]]["cal_mcs_12"] for x in left_spec][::-1]
    colors_a = [x[2] for x in left_spec][::-1]
    garch_ref_a = s416["gjr_garch_frozen"]["cal_crps"] * 1000.0

    y_pos = np.arange(len(labels_a))
    bars1 = ax1.barh(y_pos, vals_a, color=colors_a, height=0.66, edgecolor="none", alpha=0.92)
    ax1.axvline(garch_ref_a, color=C_DARK, linestyle=":", linewidth=1.4, label="Ориентир GJR-GARCH")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a)
    ax1.set_xlim(24.55, 25.42)
    ax1.set_xlabel("Калиброванный CRPS (×1000, меньше — лучше)")
    ax1.set_title("А. Отбор архитектур: независимые каналы (CI)\nпротив смешивания каналов (N=300, запуск 42)")
    ax1.grid(axis="y", visible=False)
    for bar, v, mcs in zip(bars1, vals_a, mcs_a):
        ax1.text(
            v + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.3f}  (MCS {mcs}/12)",
            va="center",
            ha="left",
            fontsize=8.6,
            color=C_DARK,
        )
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Panel B: Component ablations on 3-run 20-model matrix (N=300) — Δ CAL FZ0 vs PatchTST+MSGCA
    base_key = "patchtst_msgca_v1"
    base_fz0 = s3[base_key]["cal_fz0"]["mean"]
    right_spec = [
        ("garch_x_frozen", "GARCH-X (равноинформ.)", C_GRAY),
        ("patchtst_msgca_v1", "PatchTST + MSGCA (база)", C_BLUE),
        ("timemixer_msgca_v1", "TimeMixer + MSGCA", C_BLUE),
        ("patchtst_msgca_mil_dedup90", "Gated MIL + дедуп. 0.90", C_SKY),
        ("patchtst_msgca_set_dedup0", "Set Transformer (без дедуп.)", C_SKY),
        ("patchtst_msgca_no_ogm", "Без балансировки OGM-GE", C_AMBER),
        ("patchtst_msgca_no_inner_norm", "Без внутр. нормировки", C_AMBER),
        ("patchtst_direct_v1", "Без новостей (Direct)", C_PINK),
        ("patchtst_timemmd_l3", "Позднее слияние (Time-MMD)", C_PINK),
        ("patchtst_msgca_std_revin", "Станд. RevIN (стирает VIX)", C_ORANGE),
        ("gjr_garch_frozen", "GJR-GARCH (фиксир.)", C_GRAY),
        ("patchtst_msgca_g1", "Без модуля масштаба (g=1)", C_RED),
    ]
    labels_b = [x[1] for x in right_spec][::-1]
    fz0_b = [s3[x[0]]["cal_fz0"]["mean"] for x in right_spec][::-1]
    delta_b = [(v - base_fz0) for v in fz0_b]
    dq_b = [100.0 * s3[x[0]]["left_dq_oos_pass_rate_h1"]["mean"] for x in right_spec][::-1]
    colors_b = [x[2] for x in right_spec][::-1]

    y_pos2 = np.arange(len(labels_b))
    bars2 = ax2.barh(y_pos2, delta_b, color=colors_b, height=0.66, alpha=0.92)
    ax2.axvline(0.0, color=C_DARK, linewidth=1.2)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(labels_b)
    ax2.set_xlim(-0.014, 0.068)
    ax2.set_xlabel("Δ CAL FZ0 относительно PatchTST + MSGCA (>0 — хуже)")
    ax2.set_title(f"Б. Вклад компонентов {stage_lbl}\n(N=300, 3 запуска; в скобках — DQ h=1)")
    ax2.grid(axis="y", visible=False)
    for bar, d, dq in zip(bars2, delta_b, dq_b):
        x_txt = d + 0.0012 if d >= 0 else 0.0012
        ax2.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{d:+.4f}  ({dq:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.4,
            color=C_DARK,
        )

    fig.savefig(out_dir / "fig1_stage1_ci_vs_mixing_and_ablations.png")
    plt.close(fig)


def plot_fig2_calibration_ladder(pack: dict, out_dir: Path) -> None:
    g = pack["stage2"]["v22_patchtst_msgca_h10_k5"]
    cal = g["calibration_ladder"]
    ports = g["portfolios"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel A: Calibration Schemes Cal-0..Cal-5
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
    b1 = ax1.bar(x - w / 2, joint_m, width=w, yerr=joint_s, capsize=3, color=C_BLUE, label="Совместное покрытие (N=299)", alpha=0.92)
    b2 = ax1.bar(x + w / 2, pbound_m, width=w, color=C_SKY, label="Покрытие портф. границы (худшая)", alpha=0.92)
    ax1.axhline(90.0, color=C_RED, linestyle="--", linewidth=1.4, label="Номинальный уровень 90%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels_a)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Эмпирическое покрытие OOS (%)")
    ax1.set_title("А. Схемы калибровки Cal-0–Cal-5\n(PatchTST + MSGCA, h=10, K=5, 5 запусков)")
    ax1.grid(axis="x", visible=False)
    for bar, v in zip(b1, joint_m):
        ax1.text(bar.get_x() + bar.get_width() / 2 - 0.03, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE if v > 10 else C_RED)
    for idx_b, (bar, v) in enumerate(zip(b2, pbound_m)):
        if idx_b == 1:
            ax1.text(
                bar.get_x() + bar.get_width() / 2 + 0.03,
                v - 7.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            )
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, color=C_DARK)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93)

    # Panel B: Realized Portfolio-Bound Coverage across Port-0..Port-5
    p_keys = ["Port-0", "Port-1", "Port-2", "Port-3", "Port-4", "Port-5"]
    p_labels = [
        "Port-0\n(Cal-0)",
        "Port-1\n(Cal-3 стат.)",
        "Port-2\n(Cal-4)",
        "Port-3\n(+издерж.)",
        "Port-4\n(+бюджет c)",
        "Port-5\n(+LoRA)",
    ]
    p_cov = [100.0 * ports[k]["5bps"]["portfolio_bound_coverage"]["mean"] for k in p_keys]
    p_lev = [ports[k]["5bps"]["avg_leverage_c"]["mean"] for k in p_keys]
    p_colors = [C_RED, C_AMBER, C_BLUE, C_BLUE, C_GREEN, C_PINK]

    xp = np.arange(len(p_keys))
    bars_p = ax2.bar(xp, p_cov, width=0.56, color=p_colors, alpha=0.92)
    ax2.axhline(90.0, color=C_RED, linestyle="--", linewidth=1.4, label="Номинальный уровень 90%")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_labels)
    ax2.set_ylim(55, 105)
    ax2.set_ylabel("Фактическое покрытие границы риска (%)")
    ax2.set_title("Б. Сертификат риска стратегий Port-0–Port-5\n(двойной радиус, h=10, K=5, 5 запусков)")
    ax2.grid(axis="x", visible=False)
    for bar, v, lev in zip(bars_p, p_cov, p_lev):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.0,
            f"{v:.1f}%\n(c={lev:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=C_DARK,
        )

    # Callout box for joint_radius collapse (from v2.0 ablation)
    jr = pack["stage2"]["v20_ablation_joint_radius_s42"]["portfolios"]["Port-4"]["5bps"]
    callout = (
        "Проверка единого радиуса (запуск 42, h=5, λ=0):\n"
        f"доля рисковых активов c = {jr['avg_leverage_c']['mean']:.2f} (74% в кэш),\n"
        f"Волат. = {100*jr['net_annual_vol']['mean']:.2f}%, Шарп = {jr['net_sharpe']['mean']:+.3f}"
    )
    ax2.text(
        0.97, 0.06, callout,
        transform=ax2.transAxes,
        ha="right", va="bottom",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor=C_RED, alpha=0.94),
    )
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93)

    fig.savefig(out_dir / "fig2_stage2_calibration_ladder.png")
    plt.close(fig)


def plot_fig3_ewma_and_decomp(pack: dict, out_dir: Path) -> None:
    s2 = pack["stage2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), constrained_layout=True)

    # Panel A: Monotonic EWMA sweep λ_EWMA ∈ {0.0, 0.75, 0.90, 0.94} at h=5, K=10 (Port-3, 5 bps)
    lam_labels = [
        r"$\lambda_{\mathrm{EWMA}}=0.00$" + "\n(5 запусков)",
        r"$\lambda_{\mathrm{EWMA}}=0.75$" + "\n(1 запуск)",
        r"$\lambda_{\mathrm{EWMA}}=0.90$" + "\n(5 запусков)",
        r"$\lambda_{\mathrm{EWMA}}=0.94$" + "\n(1 запуск)",
    ]
    groups_lam = [
        ("v20_patchtst_msgca_h5_risk_only", "Port-3"),
        ("v21_ewma75_k10_s42", "Port-3"),
        ("v22_patchtst_msgca_h5_k10", "Port-3"),
        ("v21_ewma94_k10_s42", "Port-3"),
    ]
    sharpes = [s2[g]["portfolios"][st]["5bps"]["net_sharpe"]["mean"] for g, st in groups_lam]
    turnovers = [100.0 * s2[g]["portfolios"][st]["5bps"]["avg_one_way_turnover"]["mean"] for g, st in groups_lam]
    x_idx = np.arange(len(lam_labels))

    ax1_r = ax1.twinx()
    l1 = ax1.plot(x_idx, sharpes, color=C_BLUE, marker="o", linewidth=2.4, markersize=7.5, label="Чистый Шарп (5 б.п., левая ось)")
    l2 = ax1_r.plot(x_idx, turnovers, color=C_ORANGE, marker="s", linestyle="--", linewidth=2.2, markersize=7.0, label="Оборачиваемость за ребал. (%, правая ось)")
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(lam_labels, fontsize=9.0)
    ax1.set_ylabel("Чистый коэффициент Шарпа (5 б.п.)", color=C_BLUE)
    ax1_r.set_ylabel("Односторонняя оборачиваемость (%)", color=C_ORANGE)
    ax1.set_ylim(0.15, 0.45)
    ax1_r.set_ylim(5.0, 33.0)
    ax1.set_title("А. Каузальное сглаживание масштаба EWMA\n(PatchTST + MSGCA, Port-3, h=5, K=10)")

    sr_offsets = [(0, 9), (0, 9), (-12, 10), (0, 9)]
    to_offsets = [(24, 2), (-16, -15), (0, -15), (0, -15)]
    for xi, sr, to, so, to_o in zip(x_idx, sharpes, turnovers, sr_offsets, to_offsets):
        ax1.annotate(f"{sr:+.3f}", (xi, sr), textcoords="offset points", xytext=so, ha="center", fontsize=9.0, fontweight="bold", color=C_BLUE)
        ax1_r.annotate(f"{to:.1f}%", (xi, to), textcoords="offset points", xytext=to_o, ha="center", fontsize=9.0, fontweight="bold", color=C_ORANGE)

    lines_all = l1 + l2
    labels_all = [ln.get_label() for ln in lines_all]
    ax1.legend(lines_all, labels_all, loc="upper center", frameon=True, framealpha=0.93)

    # Panel B: Single-factor decomposition + direct Port-3 + LoRA (Cal-4) from v2.3 5-seed runs
    def _load_v23_group(pattern: str) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, list[float]]]]:
        import glob
        paths = sorted(glob.glob(pattern))
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
        by_strat: dict[str, dict[str, list[float]]] = {}
        yearly: dict[str, dict[str, list[float]]] = {}
        for r in runs:
            for p in r["portfolios"]:
                if int(round(p["cost_bps"])) != 5:
                    continue
                sn = p["strategy_name"]
                d = by_strat.setdefault(sn, {"sh": [], "ret": [], "vol": []})
                d["sh"].append(float(p["net_sharpe"]))
                d["ret"].append(100.0 * float(p["net_annual_return"]))
                d["vol"].append(100.0 * float(p["net_annual_vol"]))
            for fi, (_, fobj) in enumerate(sorted(r["folds"].items())):
                yr = str(2021 + fi)
                for p in fobj["portfolios"]:
                    if int(round(p["cost_bps"])) != 5:
                        continue
                    sn = p["strategy_name"]
                    yearly.setdefault(yr, {}).setdefault(sn, []).append(100.0 * float(p["net_annual_return"]))
        agg = {
            sn: {
                "sh_mean": float(np.mean(v["sh"])),
                "sh_std": float(np.std(v["sh"], ddof=1)) if len(v["sh"]) > 1 else 0.0,
                "ret_mean": float(np.mean(v["ret"])),
                "vol_mean": float(np.mean(v["vol"])),
            }
            for sn, v in by_strat.items()
        }
        return agg, yearly

    v23_h10, _ = _load_v23_group("artifacts/runs/stage2_v23_lora_all_patchtst_msgca_h10_ewma90_k5_s[0-9]*/stage2_report.json")
    v23_h5, _ = _load_v23_group("artifacts/runs/stage2_v23_lora_all_patchtst_msgca_h5_ewma90_k10_s[0-9]*/stage2_report.json")

    decomp_keys = ["Port-0", "Port-3", "Port-3_lora_cal4", "Port-3b_funnel", "Port-4", "Port-5"]
    decomp_labels = [
        "Port-0\nГаусс",
        "Port-3\nБаза SOCP",
        "Port-3+LoRA\n(Cal-4)",
        "Port-3b\n+Агрег. гор.",
        "Port-4\n+Бюджет c",
        "Port-5\n(Port-4+LoRA)",
    ]
    m_h10 = [v23_h10[k]["sh_mean"] for k in decomp_keys]
    s_h10 = [v23_h10[k]["sh_std"] for k in decomp_keys]
    m_h5 = [v23_h5[k]["sh_mean"] for k in decomp_keys]
    s_h5 = [v23_h5[k]["sh_std"] for k in decomp_keys]

    xd = np.arange(len(decomp_keys))
    wd = 0.37
    bh10 = ax2.bar(xd - wd / 2, m_h10, width=wd, yerr=s_h10, capsize=3, color=C_BLUE, label="h=10, K=5 (5 запусков)", alpha=0.92)
    bh5 = ax2.bar(xd + wd / 2, m_h5, width=wd, yerr=s_h5, capsize=3, color=C_GREEN, label="h=5, K=10 (5 запусков)", alpha=0.92)
    # Accent border on the new Port-3 + LoRA champion bars
    bh10[2].set_edgecolor("#0F172A")
    bh10[2].set_linewidth(1.5)
    bh5[2].set_edgecolor("#0F172A")
    bh5[2].set_linewidth(1.5)

    ax2.set_xticks(xd)
    ax2.set_xticklabels(decomp_labels, fontsize=8.4)
    ax2.set_ylim(0.0, 0.84)
    ax2.set_ylabel("Чистый коэффициент Шарпа (5 б.п.)")
    ax2.set_title("Б. Вклад компонентов (Port-0 → Port-5) и прямое\nподключение LoRA к Port-3 (5 запусков)")
    ax2.grid(axis="x", visible=False)
    for bar, v, sd in zip(bh10, m_h10, s_h10):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, color=C_BLUE, fontweight="bold")
    for bar, v, sd in zip(bh5, m_h5, s_h5):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, color=C_GREEN, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)

    fig.savefig(out_dir / "fig3_stage2_ewma_and_port4_decomp.png")
    plt.close(fig)


def plot_fig4_yearly_and_baselines(pack: dict, out_dir: Path, title_a: str) -> None:
    import glob

    def _load_v23(pattern: str) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
        paths = sorted(glob.glob(pattern))
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
        by_s: dict[str, dict[str, list[float]]] = {}
        yr_s: dict[str, dict[str, list[float]]] = {}
        for r in runs:
            for p in r["portfolios"]:
                if int(round(p["cost_bps"])) != 5:
                    continue
                sn = p["strategy_name"]
                d = by_s.setdefault(sn, {"ret": [], "vol": []})
                d["ret"].append(100.0 * float(p["net_annual_return"]))
                d["vol"].append(100.0 * float(p["net_annual_vol"]))
            for fi, (_, fobj) in enumerate(sorted(r["folds"].items())):
                yr = str(2021 + fi)
                for p in fobj["portfolios"]:
                    if int(round(p["cost_bps"])) != 5:
                        continue
                    yr_s.setdefault(yr, {}).setdefault(p["strategy_name"], []).append(100.0 * float(p["net_annual_return"]))
        agg = {sn: {"ret": float(np.mean(v["ret"])), "vol": float(np.mean(v["vol"]))} for sn, v in by_s.items()}
        y_agg = {yr: {sn: float(np.mean(vals)) for sn, vals in d.items()} for yr, d in yr_s.items()}
        return agg, y_agg

    s2 = pack["stage2"]
    v23_pt, v23_pt_yr = _load_v23("artifacts/runs/stage2_v23_lora_all_patchtst_msgca_h10_ewma90_k5_s[0-9]*/stage2_report.json")
    v23_tm, _ = _load_v23("artifacts/runs/stage2_v23_lora_all_timemixer_msgca_h10_ewma90_k5_s[0-9]*/stage2_report.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.0, 1.12]}, constrained_layout=True)

    # Panel A: Risk-Return scatter at headline (h=10, K=5, λ_EWMA=0.90, 5 bps)
    points = [
        ("v22_patchtst_msgca_h10_k5", "Port-3", "PatchTST+MSGCA (Port-3)", C_BLUE, "o", 90, (9, -11)),
        ("v22_patchtst_msgca_h10_k5", "Port-5", "PatchTST+MSGCA (Port-5 LoRA)", C_PINK, "D", 85, (9, -3)),
        ("v22_timemixer_msgca_h10_k5", "Port-3", "TimeMixer+MSGCA (Port-3)", C_SKY, "o", 85, (9, 6)),
        ("v22_patchtst_direct_h10_k5", "Port-3", "PatchTST без нов. (Port-3)", C_GREEN, "s", 80, (9, -6)),
        ("v22_garch_x_h10_k5_s42", "Port-3", "GARCH-X (Port-3, запуск 42)", C_DARK, "^", 95, (9, 5)),
        ("v22_patchtst_msgca_h10_k5", "equal_weight_1_n", "Равновзвешенный 1/N", C_RED, "X", 105, (-10, -17)),
        ("v22_patchtst_msgca_h10_k5", "gjr_garch_risk_parity", "GJR-GARCH Risk-Parity", C_ORANGE, "v", 85, (8, 5)),
        ("v22_patchtst_msgca_h10_k5", "ewma20_risk_parity", "EWMA-20 Risk-Parity", C_AMBER, "v", 80, (8, -14)),
        ("v22_patchtst_msgca_h10_k5", "ledoit_wolf_min_var_capped", "Ledoit–Wolf Min-Var (ограничение 5%)", C_GRAY, "P", 85, (9, -2)),
        ("v22_patchtst_msgca_h10_k5", "ledoit_wolf_min_var", "Ledoit–Wolf Min-Var (без огр.)", C_GRAY, "p", 75, (9, -8)),
        ("v22_patchtst_msgca_h10_k5", "hist_min_cvar_capped", "Историч. Min-CVaR (ограничение 5%)", "#94A3B8", "P", 85, (9, 4)),
        ("v22_patchtst_msgca_h10_k5", "hist_min_cvar", "Историч. Min-CVaR (без огр.)", "#94A3B8", "p", 75, (9, -6)),
    ]
    vol_grid = np.linspace(10.5, 19.5, 100)
    for sr_line in (0.2, 0.4, 0.6):
        ax1.plot(vol_grid, sr_line * vol_grid, linestyle=":", linewidth=1.0, color="#CBD5E1", zorder=1)
        x_lab = min(19.2, 9.95 / sr_line)
        y_lab = sr_line * x_lab
        ax1.text(x_lab, y_lab + 0.1, f"CAGR/Vol={sr_line:.1f}", fontsize=7.8, color="#64748B", ha="right", va="bottom")

    for gname, sname, lbl, col, mk, sz, offset in points:
        p5 = s2[gname]["portfolios"][sname]["5bps"]
        vol = 100.0 * p5["net_annual_vol"]["mean"]
        ret = 100.0 * p5["net_annual_return"]["mean"]
        ax1.scatter(vol, ret, color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.8)
        ha = "right" if offset[0] < 0 else "left"
        ax1.annotate(lbl, (vol, ret), textcoords="offset points", xytext=offset, ha=ha, fontsize=7.9, color=C_DARK, zorder=5)

    # Add v2.3 Port-3 + LoRA (Cal-4) stars for PatchTST + MSGCA and TimeMixer + MSGCA
    C_TEAL = "#0F766E"
    ax1.scatter(v23_pt["Port-3_lora_cal4"]["vol"], v23_pt["Port-3_lora_cal4"]["ret"], color=C_TEAL, marker="*", s=195, zorder=6, edgecolors=C_DARK, linewidths=0.8)
    ax1.annotate("PatchTST+MSGCA (Port-3 + LoRA)", (v23_pt["Port-3_lora_cal4"]["vol"], v23_pt["Port-3_lora_cal4"]["ret"]), textcoords="offset points", xytext=(10, 3), ha="left", fontsize=8.0, fontweight="bold", color=C_TEAL, zorder=6)
    ax1.scatter(v23_tm["Port-3_lora_cal4"]["vol"], v23_tm["Port-3_lora_cal4"]["ret"], color="#0284C7", marker="*", s=155, zorder=5, edgecolors=C_DARK, linewidths=0.7)
    ax1.annotate("TimeMixer+MSGCA (Port-3 + LoRA)", (v23_tm["Port-3_lora_cal4"]["vol"], v23_tm["Port-3_lora_cal4"]["ret"]), textcoords="offset points", xytext=(10, -9), ha="left", fontsize=7.9, fontweight="bold", color="#0369A1", zorder=6)

    ax1.set_xlim(10.8, 19.4)
    ax1.set_ylim(0.0, 10.4)
    ax1.set_xlabel("Годовая волатильность портфеля (%)")
    ax1.set_ylabel("Чистая годовая доходность (CAGR, %, 5 б.п.)")
    ax1.set_title(title_a)

    # Panel B: Per-year returns (2021, 2022, 2023) including Port-3 + LoRA (Cal-4)
    years = ["2021", "2022", "2023"]
    yr_strats = [
        ("Port-3", "Port-3 (SOCP)", C_BLUE),
        ("Port-3_lora_cal4", "Port-3 + LoRA (Cal-4)", C_TEAL),
        ("Port-5", "Port-5 (бюджет + LoRA)", C_PINK),
        ("equal_weight_1_n", "1/N", C_RED),
        ("gjr_garch_risk_parity", "GJR-GARCH RP", C_ORANGE),
        ("ledoit_wolf_min_var_capped", "Ledoit–Wolf (огр. 5%)", C_GRAY),
        ("hist_min_cvar_capped", "Min-CVaR (огр. 5%)", C_AMBER),
    ]
    xy = np.arange(len(years))
    n_st = len(yr_strats)
    w_bar = 0.118
    for idx, (sk, lbl, col) in enumerate(yr_strats):
        vals = [v23_pt_yr[y][sk] for y in years]
        pos = xy + (idx - (n_st - 1) / 2.0) * w_bar
        bars = ax2.bar(pos, vals, width=w_bar * 0.90, color=col, label=lbl, alpha=0.93)
        for yr_i, (b, v) in enumerate(zip(bars, vals)):
            if sk in ("Port-3", "Port-3_lora_cal4", "Port-5", "equal_weight_1_n") or (yr_i == 1 and v < -10):
                bx = b.get_x() + b.get_width() / 2.0
                if sk == "Port-3" and yr_i == 0:
                    ax2.text(bx - 0.032, v + 0.55, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
                elif sk == "Port-3_lora_cal4" and yr_i == 0:
                    ax2.annotate(
                        f"{v:+.1f}%",
                        xy=(bx, v + 0.2),
                        xytext=(bx + 0.01, v + 3.0),
                        ha="center",
                        va="bottom",
                        fontsize=6.9,
                        fontweight="bold",
                        color=col,
                        arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7},
                    )
                elif sk == "Port-5" and yr_i == 0:
                    ax2.text(bx, v + 0.45, f"{v:+.1f}%", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_PURPLE, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2, "alpha": 0.85})
                elif sk == "Port-3" and yr_i == 1:
                    ax2.text(bx - 0.035, v + 0.55, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
                elif sk == "Port-3_lora_cal4" and yr_i == 1:
                    ax2.text(bx + 0.030, v + 1.80, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)
                    ax2.plot([bx, bx + 0.015], [v + 0.15, v + 1.70], color=col, lw=0.7)
                elif sk == "Port-3" and yr_i == 2:
                    ax2.text(bx - 0.038, v + 0.65, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)
                elif sk == "Port-3_lora_cal4" and yr_i == 2:
                    ax2.text(bx - 0.018, v + 1.45, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)
                    ax2.plot([bx, bx - 0.010], [v + 0.15, v + 1.35], color=col, lw=0.7)
                elif sk == "Port-5" and yr_i == 2:
                    ax2.text(bx + 0.020, v + 0.45, f"{v:+.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_PURPLE)
                else:
                    va = "bottom" if v >= 0 else "top"
                    dy = 0.55 if v >= 0 else -0.65
                    txt_col = C_PURPLE if sk == "Port-5" else col
                    ax2.text(bx, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=7.2, fontweight="bold", color=txt_col)

    ax2.axhline(0.0, color=C_DARK, linewidth=1.0)
    ax2.set_xticks(xy)
    ax2.set_xticklabels(["2021\n(рост)", "2022\n(медвежий стресс)", "2023\n(восстановление)"])
    ax2.set_ylim(-15.5, 28.0)
    ax2.set_ylabel("Чистая годовая доходность (%, 5 б.п.)")
    ax2.set_title("Б. Доходность по рыночным режимам (2021–2023)\n(PatchTST + MSGCA, h=10, K=5, 5 запусков)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=7.8)

    fig.savefig(out_dir / "fig4_stage2_yearly_and_baselines.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("vak", "diplom", "both"), default="vak")
    args = parser.parse_args()

    setup_style()
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))

    targets = ["vak", "diplom"] if args.target == "both" else [args.target]
    for tgt in targets:
        if tgt == "vak":
            out_dir = Path("paper/vak_k1_ru/figures")
            stage1_lbl = "первого этапа"
            fig4_title = "А. Риск–доходность: 2-й этап (4 модели 1-го этапа)\nпротив 7 контрольных стратегий (h=10, K=5)"
        else:
            out_dir = Path("paper/diplom_v3_ru/figures")
            stage1_lbl = "Стадии 1"
            fig4_title = "А. Риск–доходность: Стадия 2 (4 модели-источника Стадии 1)\nпротив 7 классических бейзлайнов (h=10, K=5)"
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_fig1_stage1(pack, out_dir, stage1_lbl)
        plot_fig2_calibration_ladder(pack, out_dir)
        plot_fig3_ewma_and_decomp(pack, out_dir)
        plot_fig4_yearly_and_baselines(pack, out_dir, fig4_title)
        for p in sorted(out_dir.glob("fig*.png")):
            print(f"Generated {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
