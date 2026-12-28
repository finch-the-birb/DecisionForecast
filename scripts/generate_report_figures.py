"""Reproducible publication-grade figure generator for DecisionForecast Stage 1 (Figs 1-7)."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator  # type: ignore[import-untyped]

from src.evaluation.stage1_scoring import trapezoidal_es

# ---------------------------------------------------------------------------
# Typography & Colorblind-Safe Okabe-Ito / Academic Palette
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "svg.fonttype": "none",
    }
)

PALETTE = {
    "multimodal": "#0072B2",  # Okabe-Ito Blue
    "ci_neural": "#009E73",  # Okabe-Ito Bluish Green
    "mv_neural": "#E69F00",  # Okabe-Ito Orange
    "econometric": "#D55E00",  # Okabe-Ito Vermillion
    "purple": "#CC79A7",  # Okabe-Ito Reddish Purple
    "sky": "#56B4E9",  # Okabe-Ito Sky Blue
    "slate": "#4B5563",
    "light_bg": "#F8FAFC",
    "border": "#CBD5E1",
}

FAMILY_LABELS = {
    "multimodal": "Мультимодальные",
    "ci_neural": "Канально-независимые",
    "mv_neural": "Многомерные нейросети",
    "econometric": "Эконометрика",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "patchtst_s416_L60_meanlast_msgca": "PatchTST + кросс-модальное внимание",
    "timemixer_s416_L60_direct": "TimeMixer",
    "timemixer_s416_L60_timemmd": "TimeMixer + позднее слияние",
    "patchtst_s416_L60_meanlast_direct": "PatchTST",
    "timemixer_s416_L60_msgca": "TimeMixer + кросс-модальное внимание",
    "dlinear_s415_L60_ewma_full": "DLinear",
    "dlinear_s415_msgca_L60_t3": "DLinear + кросс-модальное внимание",
    "dlinear_s415_timemmd_L60_t3": "DLinear + позднее слияние",
    "timexer_s416_L60_no_exonorm": "TimeXer",
    "timexer_s416_L60_msgca": "TimeXer + кросс-модальное внимание",
    "timemixer_s416_L60_multivar_direct": "TimeMixer (многомерный)",
    "itransformer_s416_L60_no_exonorm": "iTransformer",
    "timemixer_s416_L60_msgca_t1": "TimeMixer + кросс-вним. (простое среднее)",
    "timemixer_s416_L60_msgca_t2": "TimeMixer + кросс-вним. (взвешенное MIL)",
    "gjr_garch_frozen": "GJR-GARCH (фиксированный)",
    "caviar_as_frozen": "CAViaR-AS",
    "gjr_garch": "GJR-GARCH (скользящий)",
    "qr_ridge": "QR-Ridge",
}

MODEL_FAMILY: dict[str, str] = {
    "patchtst_s416_L60_meanlast_msgca": "multimodal",
    "timemixer_s416_L60_msgca": "multimodal",
    "timemixer_s416_L60_timemmd": "multimodal",
    "dlinear_s415_msgca_L60_t3": "multimodal",
    "dlinear_s415_timemmd_L60_t3": "multimodal",
    "timexer_s416_L60_msgca": "multimodal",
    "timemixer_s416_L60_msgca_t1": "multimodal",
    "timemixer_s416_L60_msgca_t2": "multimodal",
    "timemixer_s416_L60_direct": "ci_neural",
    "patchtst_s416_L60_meanlast_direct": "ci_neural",
    "dlinear_s415_L60_ewma_full": "ci_neural",
    "timexer_s416_L60_no_exonorm": "mv_neural",
    "timemixer_s416_L60_multivar_direct": "mv_neural",
    "itransformer_s416_L60_no_exonorm": "mv_neural",
    "gjr_garch_frozen": "econometric",
    "gjr_garch": "econometric",
    "caviar_as_frozen": "econometric",
    "qr_ridge": "econometric",
}

FIVE_SEEDS = (42, 123, 456, 789, 2024)
DEFAULT_FALLBACK_RUNS_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "runs"


def clean_model_name(key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(key, key)


def model_color(key: str) -> str:
    return PALETTE[MODEL_FAMILY.get(key, "slate")]


def _resolve_runs_dir(runs_dir: Path) -> Path:
    if runs_dir.is_dir():
        return runs_dir
    if DEFAULT_FALLBACK_RUNS_DIR.is_dir():
        return DEFAULT_FALLBACK_RUNS_DIR
    return runs_dir


def _save_figure(fig: plt.Figure, stem: str, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        if mirror_dir.resolve() != out_dir.resolve():
            shutil.copy2(png_path, mirror_dir / png_path.name)
            shutil.copy2(svg_path, mirror_dir / svg_path.name)
    return png_path, svg_path


def _load_5seed_reports(runs_dir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for seed in FIVE_SEEDS:
        p = runs_dir / f"stage1_oos_paper_c300_s{seed}" / "oos_report.json"
        if p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                reports.append(json.load(fh))
    if not reports:
        raise FileNotFoundError(
            f"No 5-seed OOS reports found under {runs_dir} (expected stage1_oos_paper_c300_s*/oos_report.json)"
        )
    return reports


def _load_ablation_report(runs_dir: Path) -> dict[str, Any]:
    p = runs_dir / "stage1_oos_s416_ablation_c300_s42" / "oos_report.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing ablation OOS report: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Figure 1: Unified Stage 1 Plug-In Framework Architecture
# ---------------------------------------------------------------------------
def generate_fig1_architecture(out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(16.5, 9.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    # Background group zones
    zones = [
        (1.0, 29.0, 31.5, 22.0, "#EFF6FF", "#93C5FD", "Числовой контур (рынок + макро)"),
        (1.0, 3.0, 31.5, 23.0, "#ECFDF5", "#6EE7B7", "Текстовый контур (Plug-In)"),
        (34.5, 3.0, 29.5, 48.0, "#FFFBEB", "#FCD34D", "Ядро прогнозирования и слияния"),
        (66.0, 3.0, 33.0, 48.0, "#FEF2F2", "#FCA5A5", "Квантильные головы, CQR и Stage 2"),
    ]
    for zx, zy, zw, zh, fc, ec, title in zones:
        zone_patch = mpatches.FancyBboxPatch(
            (zx, zy),
            zw,
            zh,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
            linestyle="--",
            zorder=1,
        )
        ax.add_patch(zone_patch)
        ax.text(
            zx + 1.0,
            zy + zh - 1.3,
            title,
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
            va="top",
            ha="left",
            zorder=2,
        )

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fc: str = "white",
        ec: str = "#334155",
        lw: float = 1.6,
        fontsize: float = 9.0,
        bold_first: bool = True,
    ) -> tuple[float, float, float, float]:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(box)
        lines = text.split("\n")
        if bold_first and len(lines) > 1:
            ax.text(
                x + w / 2,
                y + h * 0.68,
                lines[0],
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="bold",
                color="#0F172A",
                zorder=4,
            )
            ax.text(
                x + w / 2,
                y + h * 0.30,
                "\n".join(lines[1:]),
                ha="center",
                va="center",
                fontsize=fontsize - 0.7,
                color="#334155",
                zorder=4,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                text,
                ha="center",
                va="center",
                fontsize=fontsize,
                fontweight="bold" if bold_first else "normal",
                color="#0F172A",
                zorder=4,
            )
        return (x, y, w, h)

    def draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        *,
        label: str | None = None,
        label_offset: tuple[float, float] = (0.0, 0.9),
        rad: float = 0.0,
        color: str = "#334155",
    ) -> None:
        arrow = mpatches.FancyArrowPatch(
            p1,
            p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            linewidth=1.6,
            color=color,
            zorder=5,
        )
        ax.add_patch(arrow)
        if label:
            mx = 0.5 * (p1[0] + p2[0]) + label_offset[0]
            my = 0.5 * (p1[1] + p2[1]) + label_offset[1]
            ax.text(
                mx,
                my,
                label,
                ha="center",
                va="center",
                fontsize=8.0,
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                zorder=6,
            )

    # Left-top: Market data -> Orthogonal basis + Selective RevIN
    b_mkt = draw_box(
        2.5,
        40.5,
        28.5,
        7.0,
        "Рыночные ряды OHLCV + SPY / VIX\n(N = 300 акций США, окно L = 60)",
        fc="#FFFFFF",
        ec="#0072B2",
    )
    b_revin = draw_box(
        2.5,
        30.5,
        28.5,
        7.2,
        "Ортогональный 19D базис +\nSelective RevIN (только доходность)",
        fc="#DBEAFE",
        ec="#0072B2",
    )

    # Left-bottom: News -> Plug-In EmbeddingProvider -> Plug-In TextBagAggregator
    b_news = draw_box(
        2.5,
        17.3,
        28.5,
        5.0,
        "Поток новостей FNSPID\n(каузальная привязка 16:00 ET NYSE)",
        fc="#FFFFFF",
        ec="#009E73",
    )
    b_emb = draw_box(
        2.5,
        10.7,
        28.5,
        5.0,
        "Plug-In EmbeddingProvider\n(FinBERT / любой трансформер)",
        fc="#D1FAE5",
        ec="#009E73",
    )
    b_agg = draw_box(
        2.5,
        4.1,
        28.5,
        5.0,
        "Plug-In TextBagAggregator\n(Среднее / MIL / Set Transformer)",
        fc="#D1FAE5",
        ec="#009E73",
    )

    # Center: Plug-In TSBackbone -> Modality Fusion
    b_ts = draw_box(
        36.5,
        31.0,
        25.5,
        12.5,
        "Plug-In TSBackbone\n{DLinear, PatchTST, TimeMixer,\nTimeXer, iTransformer, Custom}",
        fc="#FEF3C7",
        ec="#D97706",
        fontsize=9.5,
    )
    b_fuse = draw_box(
        36.5,
        10.5,
        25.5,
        12.5,
        "Слияние модальностей\n(Унимодальный / Позднее слияние /\nКросс-модальное внимание + OGM-GE)",
        fc="#FDE68A",
        ec="#D97706",
        fontsize=9.2,
    )

    # Right: Dual Heads -> Denorm -> Asymmetric CQR -> Risk / Stage 2
    b_iqf = draw_box(
        68.0,
        39.5,
        26.8,
        7.5,
        "Монотонная IQF-голова\n(приор Student-t, Q = 15 квантилей)",
        fc="#FFFFFF",
        ec="#D55E00",
    )
    b_scale = draw_box(
        68.0,
        29.5,
        26.8,
        7.5,
        "Каузальная голова масштаба\n(12D волатильность + новости)",
        fc="#FFFFFF",
        ec="#D55E00",
    )
    b_denorm = draw_box(
        68.0,
        20.5,
        26.8,
        6.2,
        "Денормализация\n" + r"$\hat{q}_{t,h,\tau} = \hat{\sigma}_{t,h} \cdot \tilde{q}_{t,h,\tau}$",
        fc="#FEE2E2",
        ec="#D55E00",
    )
    b_cqr = draw_box(
        68.0,
        12.0,
        26.8,
        6.2,
        "Асимметричный σ-CQR\n(похвостовая калибровка, val2 → test)",
        fc="#FEE2E2",
        ec="#B91C1C",
    )
    b_stage2 = draw_box(
        68.0,
        4.0,
        26.8,
        5.8,
        "Меры риска VaR / ES / MCS\n→ Портфель SOCP (Stage 2)",
        fc="#1E293B",
        ec="#0F172A",
        bold_first=False,
    )
    # Re-style dark Stage 2 box text in white
    for txt in ax.texts[-1:]:
        txt.set_color("white")
        txt.set_fontweight("bold")

    # Arrows: numerical stream
    draw_arrow((b_mkt[0] + b_mkt[2] / 2, b_mkt[1]), (b_revin[0] + b_revin[2] / 2, b_revin[1] + b_revin[3]))
    draw_arrow(
        (b_revin[0] + b_revin[2], b_revin[1] + b_revin[3] * 0.55),
        (b_ts[0], b_ts[1] + b_ts[3] * 0.45),
        label=r"$\mathbf{X}_{\mathrm{num}}$",
        label_offset=(0.0, 1.5),
    )

    # Arrows: text stream
    draw_arrow((b_news[0] + b_news[2] / 2, b_news[1]), (b_emb[0] + b_emb[2] / 2, b_emb[1] + b_emb[3]))
    draw_arrow((b_emb[0] + b_emb[2] / 2, b_emb[1]), (b_agg[0] + b_agg[2] / 2, b_agg[1] + b_agg[3]))
    draw_arrow(
        (b_agg[0] + b_agg[2], b_agg[1] + b_agg[3] * 0.55),
        (b_fuse[0], b_fuse[1] + b_fuse[3] * 0.30),
        label=r"$\mathbf{E}_{\mathrm{news}}$",
        label_offset=(0.0, 1.6),
        rad=-0.08,
    )

    # Center vertical arrow
    draw_arrow(
        (b_ts[0] + b_ts[2] / 2, b_ts[1]),
        (b_fuse[0] + b_fuse[2] / 2, b_fuse[1] + b_fuse[3]),
        label=r"$\mathbf{h}_{\mathrm{TS}}$",
        label_offset=(2.6, 0.0),
    )

    # Center -> Dual Heads
    draw_arrow(
        (b_fuse[0] + b_fuse[2], b_fuse[1] + b_fuse[3] * 0.72),
        (b_iqf[0], b_iqf[1] + b_iqf[3] * 0.45),
        rad=-0.12,
    )
    draw_arrow(
        (b_fuse[0] + b_fuse[2], b_fuse[1] + b_fuse[3] * 0.45),
        (b_scale[0], b_scale[1] + b_scale[3] * 0.50),
        rad=-0.05,
    )

    # Right vertical chain (route IQF -> Denorm cleanly around right margin of Scale head)
    draw_arrow(
        (b_iqf[0] + b_iqf[2] + 0.35, b_iqf[1] + b_iqf[3] * 0.42),
        (b_denorm[0] + b_denorm[2] + 0.35, b_denorm[1] + b_denorm[3] * 0.58),
        rad=-0.30,
    )
    draw_arrow(
        (b_scale[0] + b_scale[2] / 2, b_scale[1]),
        (b_denorm[0] + b_denorm[2] / 2, b_denorm[1] + b_denorm[3]),
    )
    draw_arrow(
        (b_denorm[0] + b_denorm[2] / 2, b_denorm[1]),
        (b_cqr[0] + b_cqr[2] / 2, b_cqr[1] + b_cqr[3]),
    )
    draw_arrow(
        (b_cqr[0] + b_cqr[2] / 2, b_cqr[1]),
        (b_stage2[0] + b_stage2[2] / 2, b_stage2[1] + b_stage2[3]),
    )

    fig.suptitle(
        "Унифицированный модульный фреймворк DecisionForecast (Stage 1)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    ax.text(
        50,
        52.6,
        "Каузальное мультимодальное дистрибутивное (вероятностное) прогнозирование с подключаемыми компонентами (Plug-In)",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
    )

    return _save_figure(fig, "fig1_framework_architecture", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# Figure 2: 5-Seed Benchmark Comparison (3-panel horizontal error bars)
# ---------------------------------------------------------------------------
def generate_fig2_benchmark(runs_dir: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    reports = _load_5seed_reports(runs_dir)
    model_keys = list(reports[0]["models"].keys())

    stats: dict[str, dict[str, tuple[float, float]]] = {}
    for m in model_keys:
        stats[m] = {}
        for metric in ("cal_crps", "cal_winkler", "cal_fz0"):
            vals = np.array([r["models"][m][metric] for r in reports], dtype=np.float64)
            stats[m][metric] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)

    # Order top-to-bottom by 5-seed mean cal_crps (best at top)
    ordered = sorted(model_keys, key=lambda k: stats[k]["cal_crps"][0])
    y_pos = np.arange(len(ordered))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.8), sharey=True, constrained_layout=True)

    panels = [
        ("cal_crps", "CRPS (↓ лучше)", (0.02468, 0.02502), 0.02500, "{:.5f}"),
        ("cal_winkler", "Winkler, 90%-й интервал (↓ лучше)", None, None, "{:.4f}"),
        ("cal_fz0", "L_FZ0, VaR + ES 5% (↓ лучше)", (-2.328, -2.262), -2.265, "{:.4f}"),
    ]

    for ax, (metric, title, xlim, clip_thresh, fmt) in zip(axes, panels, strict=True):
        for i, m in enumerate(ordered):
            mean_v, sd_v = stats[m][metric]
            col = model_color(m)
            if clip_thresh is not None and mean_v > clip_thresh:
                # Off-scale right-arrow annotation
                assert xlim is not None
                x_arrow_end = xlim[1] - 0.015 * (xlim[1] - xlim[0])
                x_arrow_start = xlim[1] - 0.16 * (xlim[1] - xlim[0])
                ax.annotate(
                    f"→ {fmt.format(mean_v)}",
                    xy=(x_arrow_end, i),
                    xytext=(x_arrow_start, i),
                    va="center",
                    ha="right",
                    fontsize=8.5,
                    fontweight="bold",
                    color=col,
                    bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF7ED", "ec": col, "lw": 1.0},
                    arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.4},
                )
            else:
                ax.errorbar(
                    mean_v,
                    i,
                    xerr=sd_v,
                    fmt="o",
                    color=col,
                    ecolor=col,
                    elinewidth=1.8,
                    capsize=3.5,
                    markersize=6.5,
                    zorder=4,
                )

        ax.set_title(title, pad=10)
        if xlim is not None:
            ax.set_xlim(*xlim)
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        ax.grid(False, axis="y")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([clean_model_name(m) for m in ordered])

    legend_handles = [
        Line2D([0], [0], marker="o", color=PALETTE[fam], lw=1.8, markersize=7, label=FAMILY_LABELS[fam])
        for fam in ("multimodal", "ci_neural", "mv_neural", "econometric")
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.55, -0.05),
    )
    fig.suptitle(
        "Сравнение 12 моделей бенчмарка (N = 300, 5 сидов, среднее ± std, OOS 2021–2023)",
        y=1.03,
    )

    return _save_figure(fig, "fig2_benchmark_5seed_c300", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# Figure 3: Multi-Horizon Profile & Panel DM t-Statistics
# ---------------------------------------------------------------------------
def generate_fig3_horizon_profile(runs_dir: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    reports = _load_5seed_reports(runs_dir)
    horizons = [1, 5, 10]
    h_keys = ["h1", "h5", "h10"]
    x_idx = np.arange(len(horizons))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 6.2), constrained_layout=True)

    # Panel (a): Relative improvement (%) on cal_winkler_h{1,5,10} vs GJR-GARCH (фиксированный)
    left_models = [
        ("patchtst_s416_L60_meanlast_msgca", "#0072B2", "o", "-"),
        ("timemixer_s416_L60_msgca", "#56B4E9", "s", "-"),
        ("timemixer_s416_L60_direct", "#009E73", "^", "--"),
        ("patchtst_s416_L60_meanlast_direct", "#CC79A7", "D", "--"),
        ("dlinear_s415_L60_ewma_full", "#4B5563", "v", ":"),
        ("timexer_s416_L60_no_exonorm", "#E69F00", "P", "-."),
    ]
    base_key = "gjr_garch_frozen"
    best_h1_val = None

    for m, col, marker, ls in left_models:
        if m not in reports[0]["models"]:
            continue
        means, sds = [], []
        for hk in h_keys:
            metric_k = f"cal_winkler_{hk}"
            rel = np.array(
                [
                    100.0 * (r["models"][m][metric_k] - r["models"][base_key][metric_k]) / r["models"][base_key][metric_k]
                    for r in reports
                ],
                dtype=np.float64,
            )
            means.append(float(rel.mean()))
            sds.append(float(rel.std(ddof=1)) if len(rel) > 1 else 0.0)
        ax_l.errorbar(
            x_idx,
            means,
            yerr=sds,
            color=col,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.5,
            capsize=3.5,
            label=clean_model_name(m),
        )
        if m == "patchtst_s416_L60_meanlast_msgca":
            best_h1_val = means[0]

    ax_l.axhline(0.0, color="#D55E00", linestyle="--", linewidth=1.3, label="GJR-GARCH (фиксированный) = 0%")
    if best_h1_val is not None:
        ax_l.annotate(
            f"{best_h1_val:.2f}% на h = 1",
            xy=(0, best_h1_val),
            xytext=(0.35, best_h1_val - 0.25),
            fontsize=9,
            fontweight="bold",
            color="#0072B2",
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.3},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#EFF6FF", "ec": "#0072B2"},
        )
    ax_l.set_xticks(x_idx)
    ax_l.set_xticklabels(["h = 1", "h = 5", "h = 10"])
    ax_l.set_ylabel("Изменение Winkler к GJR-GARCH, % (↓ лучше)")
    ax_l.set_title("(а) Относительный выигрыш по горизонтам (Winkler, 5 сидов)")
    ax_l.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): 5-seed mean DM t-statistics vs GJR-GARCH & unimodal PatchTST
    dm_series = [
        ("gjr_garch_frozen", "crps", "vs GJR-GARCH: CRPS", "#0072B2", "o", -0.22),
        ("gjr_garch_frozen", "wql", "vs GJR-GARCH: WQL", "#56B4E9", "s", -0.13),
        ("gjr_garch_frozen", "winkler", "vs GJR-GARCH: Winkler", "#009E73", "^", -0.04),
        ("gjr_garch_frozen", "fz0", "vs GJR-GARCH: L_FZ0", "#E69F00", "D", 0.05),
        ("patchtst_s416_L60_meanlast_direct", "winkler", "vs PatchTST (унимод.): Winkler", "#CC79A7", "v", 0.14),
        ("patchtst_s416_L60_meanlast_direct", "fz0", "vs PatchTST (унимод.): L_FZ0", "#D55E00", "P", 0.23),
    ]

    for cand, met, label, col, marker, offset in dm_series:
        if cand not in reports[0].get("pairwise", {}):
            continue
        means, err_lo, err_hi, all_holm = [], [], [], []
        for hk in h_keys:
            vals = np.array([r["pairwise"][cand][hk][met]["dm_statistic"] for r in reports], dtype=np.float64)
            holm = all(bool(r["pairwise"][cand][hk][met]["dm_reject_holm"]) for r in reports)
            m_val = float(vals.mean())
            means.append(m_val)
            err_lo.append(max(0.0, m_val - float(vals.min())))
            err_hi.append(max(0.0, float(vals.max()) - m_val))
            all_holm.append(holm)
        xs = x_idx + offset
        ax_r.errorbar(
            xs,
            means,
            yerr=[err_lo, err_hi],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=1.5,
            capsize=3.0,
            markersize=6.5,
            label=label,
        )
        for xi, yi, hi, is_holm in zip(xs, means, err_hi, all_holm, strict=True):
            if is_holm:
                ax_r.text(xi, yi + hi + 0.35, "★", ha="center", va="bottom", fontsize=9.5, color=col)

    ax_r.axhline(0.0, color="#475569", linestyle="--", linewidth=1.2)
    ax_r.axhline(1.96, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax_r.text(2.42, 2.05, "z = 1.96", fontsize=8, color="#64748B", ha="right")
    ax_r.set_xticks(x_idx)
    ax_r.set_xticklabels(["h = 1", "h = 5", "h = 10"])
    ax_r.set_ylabel("Панельная DM t-статистика (среднее, [min, max])")
    ax_r.set_title("(б) Значимость DM: TimeMixer + кросс-вним. против баз (★ = 5/5 сидов)")
    ax_r.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Профиль качества по горизонтам прогнозирования (h ∈ {1, 5, 10}, N = 300, 5 сидов)",
        y=1.03,
    )
    return _save_figure(fig, "fig3_horizon_profile_dm", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# Figure 4: 12-Slice CAL MCS Survival Heatmap (0/5 .. 5/5)
# ---------------------------------------------------------------------------
def generate_fig4_mcs_heatmap(runs_dir: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    reports = _load_5seed_reports(runs_dir)
    n_seeds = len(reports)
    model_keys = list(reports[0]["models"].keys())

    h_keys = ("h1", "h5", "h10")
    metrics = ("crps", "wql", "winkler", "fz0")
    metric_labels = {"crps": "CRPS", "wql": "WQL", "winkler": "Winkler", "fz0": "L_FZ0"}

    # Compute survival counts [M, 12]
    counts: dict[str, list[int]] = {}
    for m in model_keys:
        row: list[int] = []
        for hk in h_keys:
            for met in metrics:
                c = sum(1 for r in reports if m in r["mcs"][hk][met]["mcs_names"])
                row.append(c)
        counts[m] = row

    ordered = sorted(model_keys, key=lambda k: (-sum(counts[k]), np.mean([r["models"][k]["cal_crps"] for r in reports])))
    mat = np.array([counts[m] for m in ordered], dtype=np.int32)

    fig, ax = plt.subplots(figsize=(14.5, 6.8), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("mcs_blue", ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#0F2F6B"])
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=n_seeds, aspect="auto")

    col_labels = [metric_labels[met] for _ in h_keys for met in metrics]
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels([clean_model_name(m) for m in ordered], fontsize=9.5)

    # Cell annotations
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat[i, j])
            txt_col = "white" if val >= max(3, int(0.6 * n_seeds)) else "#0F172A"
            ax.text(j, i, f"{val}/{n_seeds}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)
        avg_12 = sum(counts[ordered[i]]) / float(n_seeds)
        ax.text(
            mat.shape[1] - 0.35,
            i,
            f"  {avg_12:.1f}/12",
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    ax.text(
        mat.shape[1] - 0.35,
        -0.85,
        "  Среднее",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#334155",
    )

    # Vertical dividers between horizons & top horizon labels
    for sep in (3.5, 7.5):
        ax.axvline(sep, color="#0F172A", linewidth=2.0)
    for idx, h_lbl in enumerate(("Горизонт h = 1", "Горизонт h = 5", "Горизонт h = 10")):
        ax.text(
            idx * 4 + 1.5,
            -0.85,
            h_lbl,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xlim(-0.5, mat.shape[1] + 1.35)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label(f"Выживание в CAL MCS (из {n_seeds} сидов)", fontsize=9.5)
    cbar.set_ticks(list(range(n_seeds + 1)))

    fig.suptitle(
        "Тепловая карта выживания в Model Confidence Set (CAL MCS, α = 0.10, 12 срезов × 5 сидов)",
        y=1.04,
    )
    return _save_figure(fig, "fig4_mcs_heatmap_5seed", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# Figure 5: Structural Ablations (N=300, seed=42)
# ---------------------------------------------------------------------------
def generate_fig5_ablations(runs_dir: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    rep = _load_ablation_report(runs_dir)
    models = rep["models"]

    def mcs_count(m: str) -> int:
        return sum(
            1
            for hk in ("h1", "h5", "h10")
            for met in ("crps", "wql", "winkler", "fz0")
            if m in rep["mcs"][hk][met]["mcs_names"]
        )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16.0, 6.4), constrained_layout=True)

    # Panel (a): Channel Independence vs Multivariate Mixing
    ci_keys = [
        "timemixer_s416_L60_direct",
        "patchtst_s416_L60_meanlast_direct",
        "timexer_s416_L60_no_exonorm",
        "itransformer_s416_L60_no_exonorm",
        "timemixer_s416_L60_multivar_direct",
    ]
    ci_keys = [k for k in ci_keys if k in models]
    y_a = np.arange(len(ci_keys))
    crps_a = [models[k]["cal_crps"] for k in ci_keys]
    cols_a = [model_color(k) for k in ci_keys]

    ax_a.barh(y_a, crps_a, color=cols_a, height=0.58, alpha=0.90, edgecolor="#1E293B", linewidth=0.8)
    min_c = min(crps_a)
    max_c = max(crps_a)
    ax_a.set_xlim(min_c - 0.00018, max_c + 0.00052)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([clean_model_name(k) for k in ci_keys])
    ax_a.invert_yaxis()
    ax_a.set_xlabel("CRPS (↓ лучше)")
    ax_a.set_title("(а) Канальная независимость против смешивания каналов")

    base_tm = models.get("timemixer_s416_L60_direct", {}).get("cal_crps", min_c)
    for i, k in enumerate(ci_keys):
        val = crps_a[i]
        mc = mcs_count(k)
        extra = ""
        if k == "timemixer_s416_L60_multivar_direct" and base_tm > 0:
            pct = 100.0 * (val - base_tm) / base_tm
            extra = f"  (+{pct:.2f}% CRPS)"
        ax_a.text(
            val + 0.000015,
            i,
            f"{val:.5f}  [MCS {mc}/12]{extra}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if k == "timemixer_s416_L60_multivar_direct" else "normal",
            color="#9A3412" if k == "timemixer_s416_L60_multivar_direct" else "#0F172A",
        )

    # Panel (b): Fusion Mechanisms & News Aggregators (Winkler + MCS badges)
    panel_b_items: list[tuple[str, str, str]] = [
        ("timemixer_s416_L60_msgca", "TimeMixer + кросс-вним. (Set Transformer)", "#0072B2"),
        ("timemixer_s416_L60_msgca_t1", "TimeMixer + кросс-вним. (простое среднее)", "#56B4E9"),
        ("timemixer_s416_L60_msgca_t2", "TimeMixer + кросс-вним. (взвешенное MIL)", "#56B4E9"),
        ("timemixer_s416_L60_direct", "TimeMixer (унимодальная)", "#009E73"),
        ("timemixer_s416_L60_timemmd", "TimeMixer + позднее слияние", "#E69F00"),
        ("patchtst_s416_L60_meanlast_msgca", "PatchTST + кросс-модальное внимание", "#0072B2"),
        ("patchtst_s416_L60_meanlast_direct", "PatchTST (унимодальная)", "#009E73"),
        ("dlinear_s415_msgca_L60_t3", "DLinear + кросс-модальное внимание", "#0072B2"),
        ("dlinear_s415_timemmd_L60_t3", "DLinear + позднее слияние", "#E69F00"),
        ("dlinear_s415_L60_ewma_full", "DLinear (унимодальная)", "#009E73"),
    ]
    panel_b_items = [item for item in panel_b_items if item[0] in models]
    y_b = np.arange(len(panel_b_items))
    wink_b = [models[k]["cal_winkler"] for k, _, _ in panel_b_items]
    cols_b = [c for _, _, c in panel_b_items]

    ax_b.barh(y_b, wink_b, color=cols_b, height=0.62, alpha=0.90, edgecolor="#1E293B", linewidth=0.7)
    min_w = min(wink_b)
    max_w = max(wink_b)
    ax_b.set_xlim(min_w - 0.0012, max_w + 0.0032)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl, _ in panel_b_items], fontsize=8.8)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Winkler, 90%-й интервал (↓ лучше)")
    ax_b.set_title("(б) Механизм слияния и агрегатор новостей")

    for i, (k, _, _) in enumerate(panel_b_items):
        val = wink_b[i]
        mc = mcs_count(k)
        ax_b.text(
            val + 0.00012,
            i,
            f"{val:.4f}  [MCS {mc}/12]",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#0F172A",
        )

    fig.suptitle(
        "Структурные абляции архитектуры и мультимодального слияния (N = 300, сид 42)",
        y=1.03,
    )
    return _save_figure(fig, "fig5_ablations_summary", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# Figures 6 & 7: 10-Day Quantile Forecast Fans & Predictive Density "Bells"
# ---------------------------------------------------------------------------
def reconstruct_monotone_pdf(
    quantiles: np.ndarray,
    q_values: np.ndarray,
    n_grid: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct smooth PDF f(y) = (dQ(tau)/dtau)^(-1) via monotone PchipInterpolator."""
    taus = np.asarray(quantiles, dtype=np.float64)
    q_mono = np.asarray(q_values, dtype=np.float64).copy()
    # Enforce strict monotonicity with >= 1e-6 increments so dQ/dtau > 0 everywhere
    for i in range(1, len(q_mono)):
        q_mono[i] = max(q_mono[i - 1] + 1e-6, q_mono[i])

    pchip = PchipInterpolator(taus, q_mono)
    tau_grid = np.linspace(float(taus[0]), float(taus[-1]), n_grid)
    y_grid = pchip(tau_grid)
    dq_dtau = np.maximum(pchip.derivative()(tau_grid), 1e-6)
    pdf = 1.0 / dq_dtau
    return y_grid, pdf


def _load_bells_bundle(bells_npz: Path) -> dict[str, Any]:
    if not bells_npz.is_file():
        raise FileNotFoundError(f"Missing bells showcase bundle: {bells_npz}")
    with np.load(bells_npz, allow_pickle=False) as data:
        cal_preds = np.asarray(data["cal_preds"], dtype=np.float64)
        raw_preds = np.asarray(data["raw_preds"], dtype=np.float64) if "raw_preds" in data else cal_preds.copy()
        valid_mask = (
            np.asarray(data["valid_mask"], dtype=bool)
            if "valid_mask" in data
            else np.ones(data["revin_sigma"].shape, dtype=bool)
        )
        news_count = (
            np.asarray(data["news_count"], dtype=np.int32)
            if "news_count" in data
            else np.asarray(data["day_has_news"], dtype=np.int32)
        )
        return {
            "dates": np.asarray(data["dates"], dtype=str),
            "tickers": np.asarray(data["tickers"], dtype=str),
            "quantiles": np.asarray(data["quantiles"], dtype=np.float64),
            "model_names": [str(m) for m in data["model_names"]],
            "cal_preds": cal_preds,
            "raw_preds": raw_preds,
            "targets": np.asarray(data["targets"], dtype=np.float64),
            "valid_mask": valid_mask,
            "revin_sigma": np.asarray(data["revin_sigma"], dtype=np.float64),
            "news_count": news_count,
            "day_has_news": np.asarray(data["day_has_news"], dtype=bool),
        }


def _select_showcase_tickers(
    tickers: np.ndarray,
    targets: np.ndarray,
    revin_sigma: np.ndarray,
    day_has_news: np.ndarray,
    max_tickers: int = 3,
) -> list[int]:
    """Select clean liquid showcase tickers, excluding extreme >100% single-window meme anomalies."""
    n_tickers = len(tickers)
    clean_indices = [
        k for k in range(n_tickers) if float(np.nanmax(np.abs(targets[:, k, :]))) <= 1.0
    ]
    pool = clean_indices if clean_indices else list(range(n_tickers))

    preferred_order = ("NVDA", "TSLA", "BABA")
    ticker_strs = [str(t) for t in tickers]
    selected: list[int] = []
    for name in preferred_order:
        if name in ticker_strs:
            idx = ticker_strs.index(name)
            if idx in pool and idx not in selected:
                selected.append(idx)

    remaining = [k for k in pool if k not in selected]
    remaining.sort(
        key=lambda k: (float(np.mean(day_has_news[:, k])), float(np.nanmedian(revin_sigma[:, k]))),
        reverse=True,
    )
    selected.extend(remaining)
    return selected[:max_tickers]


def _select_calm_and_shock_days(
    revin_sigma: np.ndarray,
    day_has_news: np.ndarray,
    valid_mask: np.ndarray,
    k_idx: int,
) -> tuple[int, int]:
    """Select one calm origin day and one p92 high-volatility news origin day for ticker k_idx."""
    vt = np.where(valid_mask[:, k_idx])[0]
    if len(vt) == 0:
        vt = np.arange(revin_sigma.shape[0])

    calm_day = int(vt[np.argmin(revin_sigma[vt, k_idx])])
    news_vt = vt[day_has_news[vt, k_idx]]
    cand = news_vt if len(news_vt) > 0 else vt
    p92_sigma = float(np.percentile(revin_sigma[vt, k_idx], 92))
    shock_day = int(cand[np.argmin(np.abs(revin_sigma[cand, k_idx] - p92_sigma))])
    if shock_day == calm_day and len(vt) > 1:
        shock_day = int(cand[np.argmax(revin_sigma[cand, k_idx])])
        if shock_day == calm_day:
            shock_day = int(vt[np.argmax(revin_sigma[vt, k_idx])])
    return calm_day, shock_day


def _resolve_showcase_model_indices(model_names: Sequence[str]) -> tuple[int, int, int]:
    """Resolve (patchtst_idx, timemixer_idx, garch_idx) with safe fallbacks."""
    idx_garch = len(model_names) - 1
    for i, m in enumerate(model_names):
        if "gjr_garch" in m:
            idx_garch = i
            break

    idx_patch = next((i for i, m in enumerate(model_names) if "patchtst" in m), -1)
    idx_mix = next((i for i, m in enumerate(model_names) if "timemixer" in m), -1)
    non_garch = [i for i in range(len(model_names)) if i != idx_garch]
    fallback_neural = non_garch[0] if non_garch else 0

    if idx_patch < 0:
        idx_patch = fallback_neural
    if idx_mix < 0:
        idx_mix = idx_patch
    return idx_patch, idx_mix, idx_garch


def generate_fig6_fans_10d(bells_npz: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    bundle = _load_bells_bundle(bells_npz)
    dates = bundle["dates"]
    tickers = bundle["tickers"]
    quantiles = bundle["quantiles"]
    model_names = bundle["model_names"]
    cal_preds = bundle["cal_preds"]  # [M, T, K, H, Q], cumulative log-returns over h=1..H
    targets = bundle["targets"]  # [T, K, H], cumulative log-returns over h=1..H
    valid_mask = bundle["valid_mask"]
    revin_sigma = bundle["revin_sigma"]
    news_count = bundle["news_count"]
    day_has_news = bundle["day_has_news"]

    idx_patch, idx_mix, idx_garch = _resolve_showcase_model_indices(model_names)
    sel_tickers = _select_showcase_tickers(tickers, targets, revin_sigma, day_has_news, max_tickers=3)
    cols = max(1, len(sel_tickers))

    q05_i = int(np.argmin(np.abs(quantiles - 0.05)))
    q25_i = int(np.argmin(np.abs(quantiles - 0.25)))
    q50_i = int(np.argmin(np.abs(quantiles - 0.50)))
    q75_i = int(np.argmin(np.abs(quantiles - 0.75)))
    q95_i = int(np.argmin(np.abs(quantiles - 0.95)))

    horizon = targets.shape[2]
    h_axis = np.arange(0, horizon + 1)

    def _pct_curve(arr_1d: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], 100.0 * arr_1d])

    fig, axes = plt.subplots(2, cols, figsize=(5.5 * cols, 8.8), constrained_layout=True, squeeze=False)
    panel_letters = ("а", "б", "в", "г", "д", "е")

    for c, k_idx in enumerate(sel_tickers):
        ticker_lbl = str(tickers[k_idx])
        calm_day, shock_day = _select_calm_and_shock_days(revin_sigma, day_has_news, valid_mask, k_idx)

        for r_idx, (day_i, regime_lbl) in enumerate(((calm_day, "спокойный"), (shock_day, "шок / новости"))):
            ax = axes[r_idx, c]
            tag = panel_letters[r_idx * cols + c]

            # Realized 10-day cumulative trajectory
            y_real = _pct_curve(targets[day_i, k_idx, :])
            garch_05 = _pct_curve(cal_preds[idx_garch, day_i, k_idx, :, q05_i])
            garch_95 = _pct_curve(cal_preds[idx_garch, day_i, k_idx, :, q95_i])

            if c == 0 or (c == 1 and idx_mix == idx_patch):
                m_prim = idx_patch
                prim_col = "#0072B2"
                p_lbl = clean_model_name(model_names[m_prim])
                q05 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q05_i])
                q25 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q25_i])
                q50 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q50_i])
                q75 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q75_i])
                q95 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q95_i])

                ax.fill_between(h_axis, q05, q95, color=prim_col, alpha=0.18, label=f"{p_lbl}: 90% коридор")
                ax.fill_between(h_axis, q25, q75, color=prim_col, alpha=0.36, label=f"{p_lbl}: 50% коридор")
                ax.plot(h_axis, q50, color=prim_col, lw=1.7, label=f"{p_lbl}: медиана")
                ax.plot(h_axis, garch_05, color="#D55E00", lw=1.5, ls="--", label="GJR-GARCH: 90% границы")
                ax.plot(h_axis, garch_95, color="#D55E00", lw=1.5, ls="--")
            elif c == 1:
                m_prim = idx_mix
                prim_col = "#009E73"
                p_lbl = clean_model_name(model_names[m_prim])
                q05 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q05_i])
                q25 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q25_i])
                q50 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q50_i])
                q75 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q75_i])
                q95 = _pct_curve(cal_preds[m_prim, day_i, k_idx, :, q95_i])

                ax.fill_between(h_axis, q05, q95, color=prim_col, alpha=0.18, label=f"{p_lbl}: 90% коридор")
                ax.fill_between(h_axis, q25, q75, color=prim_col, alpha=0.36, label=f"{p_lbl}: 50% коридор")
                ax.plot(h_axis, q50, color=prim_col, lw=1.7, label=f"{p_lbl}: медиана")
                ax.plot(h_axis, garch_05, color="#D55E00", lw=1.5, ls="--", label="GJR-GARCH: 90% границы")
                ax.plot(h_axis, garch_95, color="#D55E00", lw=1.5, ls="--")
            else:
                # Direct 3-model comparison on Column 2 (BABA)
                p05 = _pct_curve(cal_preds[idx_patch, day_i, k_idx, :, q05_i])
                p95 = _pct_curve(cal_preds[idx_patch, day_i, k_idx, :, q95_i])
                p50 = _pct_curve(cal_preds[idx_patch, day_i, k_idx, :, q50_i])
                ax.fill_between(
                    h_axis,
                    p05,
                    p95,
                    color="#0072B2",
                    alpha=0.16,
                    label=f"{clean_model_name(model_names[idx_patch])}: 90%",
                )
                ax.plot(h_axis, p50, color="#0072B2", lw=1.5)

                if idx_mix != idx_patch:
                    m05 = _pct_curve(cal_preds[idx_mix, day_i, k_idx, :, q05_i])
                    m95 = _pct_curve(cal_preds[idx_mix, day_i, k_idx, :, q95_i])
                    m50 = _pct_curve(cal_preds[idx_mix, day_i, k_idx, :, q50_i])
                    ax.plot(
                        h_axis,
                        m05,
                        color="#009E73",
                        lw=1.5,
                        ls="-.",
                        label=f"{clean_model_name(model_names[idx_mix])}: 90%",
                    )
                    ax.plot(h_axis, m95, color="#009E73", lw=1.5, ls="-.")
                    ax.plot(h_axis, m50, color="#009E73", lw=1.1, ls=":")

                ax.plot(h_axis, garch_05, color="#D55E00", lw=1.5, ls="--", label="GJR-GARCH: 90%")
                ax.plot(h_axis, garch_95, color="#D55E00", lw=1.5, ls="--")

            ax.plot(h_axis, y_real, color="#0F172A", lw=2.0, marker="o", markersize=3.5, zorder=5, label="Факт")
            ax.axhline(0.0, color="#94A3B8", lw=0.9, ls=":", zorder=1)

            sig_pct = 100.0 * float(revin_sigma[day_i, k_idx])
            n_news = int(news_count[day_i, k_idx])
            ax.set_title(
                f"({tag}) {ticker_lbl} — {regime_lbl}\n"
                f"t₀ = {dates[day_i]} (σ = {sig_pct:.1f}%, {n_news} нов.)",
                fontsize=10.5,
            )
            ax.set_xticks([0, 2, 4, 6, 8, horizon])
            ax.set_xlim(0, horizon)
            if r_idx == 1:
                ax.set_xlabel("Горизонт прогноза h, торговые дни")
            if c == 0:
                ax.set_ylabel("Накопленная лог-доходность, %")
            if r_idx == 0:
                y_lo, y_hi = ax.get_ylim()
                span = max(1e-3, y_hi - y_lo)
                ax.set_ylim(y_lo, y_hi + 0.24 * span)
                ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle(
        "Веерные 10-дневные квантильные прогнозы в спокойном и стрессовом режимах (Fold 2, 2022)",
        y=1.03,
    )
    return _save_figure(fig, "fig6_quantile_fans_10d", out_dir, mirror_dir)


def generate_fig7_densities(bells_npz: Path, out_dir: Path, mirror_dir: Path | None) -> tuple[Path, Path]:
    bundle = _load_bells_bundle(bells_npz)
    dates = bundle["dates"]
    tickers = bundle["tickers"]
    quantiles = bundle["quantiles"]
    model_names = bundle["model_names"]
    cal_preds = bundle["cal_preds"]  # Used ONLY for calibrated 5% VaR and ES vertical markers
    raw_preds = bundle["raw_preds"]  # Used for smooth monotone PDF reconstruction (no endpoint_only pinching)
    targets = bundle["targets"]
    valid_mask = bundle["valid_mask"]
    revin_sigma = bundle["revin_sigma"]
    news_count = bundle["news_count"]
    day_has_news = bundle["day_has_news"]

    idx_patch, idx_mix, idx_garch = _resolve_showcase_model_indices(model_names)
    sel_tickers = _select_showcase_tickers(tickers, targets, revin_sigma, day_has_news, max_tickers=2)
    k0 = sel_tickers[0]
    k1 = sel_tickers[1] if len(sel_tickers) > 1 else sel_tickers[0]

    q05_i = int(np.argmin(np.abs(quantiles - 0.05)))
    horizon = targets.shape[2]
    h1_idx = 0
    h10_idx = min(9, horizon - 1)

    row_specs = [
        (k0, h1_idx, f"h = {h1_idx + 1}", ("а", "б")),
        (k1, h10_idx, f"h = {h10_idx + 1}", ("в", "г")),
    ]

    plot_models: list[tuple[int, str, str, float]] = [(idx_patch, "#0072B2", "-", 2.1)]
    if idx_mix != idx_patch:
        plot_models.append((idx_mix, "#009E73", "-.", 1.9))
    if idx_garch not in (idx_patch, idx_mix):
        plot_models.append((idx_garch, "#D55E00", "--", 1.9))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), constrained_layout=True)

    for r_idx, (k_idx, h_idx, h_lbl, tags) in enumerate(row_specs):
        ticker_lbl = str(tickers[k_idx])
        calm_day, shock_day = _select_calm_and_shock_days(revin_sigma, day_has_news, valid_mask, k_idx)

        for c_idx, (day_i, reg_lbl) in enumerate(((calm_day, "спокойный день"), (shock_day, "всплеск волатильности / новости"))):
            ax = axes[r_idx, c_idx]
            tag = tags[c_idx]

            y_true_pct = 100.0 * float(targets[day_i, k_idx, h_idx])
            x_lows = [y_true_pct]
            x_highs = [y_true_pct]
            max_pdf = 0.0

            for m_idx, col, ls, lw in plot_models:
                q_raw = raw_preds[m_idx, day_i, k_idx, h_idx, :]
                y_grid, pdf = reconstruct_monotone_pdf(quantiles, q_raw)
                y_pct = 100.0 * y_grid
                pdf_pct = pdf / 100.0
                max_pdf = max(max_pdf, float(np.max(pdf_pct)))

                lbl = clean_model_name(model_names[m_idx])
                ax.plot(y_pct, pdf_pct, color=col, lw=lw, ls=ls, label=lbl, zorder=4)
                x_lows.append(float(y_pct[0]))
                x_highs.append(float(y_pct[-1]))

                if m_idx in (idx_patch, idx_garch):
                    q_cal = cal_preds[m_idx, day_i, k_idx, h_idx, :]
                    var_05 = 100.0 * float(q_cal[q05_i])
                    es_05 = -100.0 * float(trapezoidal_es(q_cal, quantiles=quantiles.tolist(), beta=0.05))
                    x_lows.extend([var_05, es_05])
                    if m_idx == idx_patch:
                        mask_tail = y_pct <= var_05
                        if np.any(mask_tail):
                            ax.fill_between(
                                y_pct[mask_tail],
                                0.0,
                                pdf_pct[mask_tail],
                                color=col,
                                alpha=0.16,
                                label="Хвост 5% VaR (: VaR, -. ES)",
                            )
                        ax.axvline(var_05, color=col, ls=":", lw=1.4, alpha=0.90)
                        ax.axvline(es_05, color=col, ls="-.", lw=1.2, alpha=0.80)
                    else:
                        ax.axvline(var_05, color=col, ls=":", lw=1.3, alpha=0.85)
                        ax.axvline(es_05, color=col, ls="-.", lw=1.1, alpha=0.75)

            ax.scatter(
                [y_true_pct],
                [0.0],
                marker="D",
                s=46,
                color="#0F172A",
                zorder=6,
                clip_on=False,
                label=f"Факт ({y_true_pct:+.1f}%)",
            )

            x_lo = min(x_lows)
            x_hi = max(x_highs)
            pad = max(1.0, 0.06 * (x_hi - x_lo))
            ax.set_xlim(x_lo - pad, x_hi + pad)
            ax.set_ylim(0.0, max(1e-4, max_pdf * 1.22))

            sig_pct = 100.0 * float(revin_sigma[day_i, k_idx])
            n_news = int(news_count[day_i, k_idx])
            ax.set_title(
                f"({tag}) {ticker_lbl}, {h_lbl} — {reg_lbl}\n"
                f"t₀ = {dates[day_i]} (σ = {sig_pct:.1f}%, {n_news} нов.)",
                fontsize=10.5,
            )
            x_lbl = "Однодневная лог-доходность, %" if h_idx == 0 else f"Накопленная лог-доходность за {h_idx + 1} дн., %"
            ax.set_xlabel(x_lbl)
            if c_idx == 0:
                ax.set_ylabel("Плотность вероятности f(y)")
            ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Восстановленные плотности распределения (сырые квантили) и откалиброванные пороги 5% VaR / ES",
        y=1.02,
    )
    return _save_figure(fig, "fig7_predictive_densities", out_dir, mirror_dir)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Stage 1 publication figures (Figs 1-7).")
    parser.add_argument(
        "--mode",
        choices=("local", "bells", "export-showcase"),
        default="local",
        help="local: Figs 1-5 from OOS JSONs; bells: Figs 6-7 from .npz; export-showcase: export Fold-2 .npz.",
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/report/figures"))
    parser.add_argument("--mirror-dir", type=Path, default=Path("Articles/text/figures"))
    parser.add_argument("--bells-npz", type=Path, default=Path("artifacts/figures_data/bells_fold2_s42.npz"))
    parser.add_argument("--export-showcase-npz", type=Path, default=None)
    parser.add_argument("--fold2-spec", action="append", default=[])
    parser.add_argument("--data-root", type=Path, default=Path("Data/FNSPID"))
    parser.add_argument("--ticker-set", type=str, default="paper_clean_300")
    parser.add_argument("--top-k-tickers", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mirror_dir = None if str(args.mirror_dir) in ("", ".") else args.mirror_dir

    if args.mode == "export-showcase" or args.export_showcase_npz is not None:
        from scripts.export_showcase_bells import (
            _parse_fold2_spec,
            export_showcase_bells,
        )

        out_npz = args.export_showcase_npz or args.bells_npz
        specs = [_parse_fold2_spec(s) for s in args.fold2_spec]
        export_showcase_bells(
            specs,
            data_root=args.data_root,
            ticker_set=args.ticker_set,
            top_k_tickers=args.top_k_tickers,
            output_path=out_npz,
        )
        return 0

    if args.mode == "local":
        runs_dir = _resolve_runs_dir(args.runs_dir)
        generate_fig1_architecture(args.out_dir, mirror_dir)
        generate_fig2_benchmark(runs_dir, args.out_dir, mirror_dir)
        generate_fig3_horizon_profile(runs_dir, args.out_dir, mirror_dir)
        generate_fig4_mcs_heatmap(runs_dir, args.out_dir, mirror_dir)
        generate_fig5_ablations(runs_dir, args.out_dir, mirror_dir)
        return 0

    if args.mode == "bells":
        generate_fig6_fans_10d(args.bells_npz, args.out_dir, mirror_dir)
        generate_fig7_densities(args.bells_npz, args.out_dir, mirror_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
