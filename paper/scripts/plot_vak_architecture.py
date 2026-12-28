"""Publication-grade 300-DPI End-to-End Two-Stage Architecture Schematic (Russian VAK K1).

Saves to: paper/vak_k1_ru/figures/fig0_architecture_two_stage.png
Uses clean matplotlib mathtext subscripts, zero code jargon / zero calques, and zero arrow crossings.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path("paper/vak_k1_ru/figures/fig0_architecture_two_stage.png")


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = "#FFFFFF",
    ec: str = "#1E3A8A",
    lw: float = 1.6,
    title_col: str = "#0F172A",
    sub_col: str = "#334155",
    title_fs: float = 9.4,
    sub_fs: float = 8.1,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.011,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_col,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.29,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_col,
            linespacing=1.28,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_col,
            linespacing=1.22,
            zorder=zorder + 1,
        )


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.6,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(15.6, 8.9), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Main Title
    ax.text(
        0.50,
        0.974,
        "Двухэтапная каузальная архитектура прогнозирования риска и оптимизации портфеля",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    # =========================================================================
    # BAND 1 (TOP): ЭТАП 1 — ВЕРОЯТНОСТНЫЙ ПРОГНОЗ РИСКА (N = 299)
    # =========================================================================
    band1 = FancyBboxPatch(
        (0.015, 0.460),
        0.970,
        0.482,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#0284C7",
        linewidth=1.6,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band1)
    ax.text(
        0.030,
        0.920,
        r"ЭТАП 1. Вероятностное прогнозирование рыночного риска ($N = 299$ акций, ADR и REIT США, окно $L = 60$, горизонт $H = 10$)",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#0369A1",
        zorder=2,
    )

    # Branch 1A (top row): Log-return series -> Selective RevIN -> Time-series encoder
    draw_box(
        ax, 0.032, 0.778, 0.195, 0.112,
        "Ряд лог-доходностей",
        r"$r_{s,k}$ за окно $L = 60$ дней" + "\n(без смешивания каналов)",
        fc="#EFF6FF", ec="#2563EB",
    )
    draw_box(
        ax, 0.258, 0.778, 0.200, 0.112,
        "Селективная нормализация",
        r"Центрирование + масштаб $\sigma_{t,k}$" + "\n(обнуление сдвига на выходе)",
        fc="#DBEAFE", ec="#1D4ED8",
    )
    draw_box(
        ax, 0.488, 0.778, 0.190, 0.112,
        "Энкодер временного ряда",
        "PatchTST / TimeMixer / TimeXer\n(независимо по активам)",
        fc="#FEF3C7", ec="#D97706",
        title_fs=8.9, sub_fs=7.6,
    )

    # Branch 1B (middle row): News -> FinBERT -> Dedup + Set/MIL (placed in middle so it feeds MSGCA cleanly without crossing HAR!)
    draw_box(
        ax, 0.032, 0.630, 0.195, 0.112,
        "Новости FNSPID",
        "Дневные метки 00:00 UTC\n(фильтр Жаккара 0.85; сдвиг D−1)",
        fc="#ECFDF5", ec="#059669",
        sub_fs=7.3,
    )
    draw_box(
        ax, 0.258, 0.630, 0.175, 0.112,
        "Замороженный FinBERT",
        "Модель до 2021 г.\n(без утечки будущего)",
        fc="#D1FAE5", ec="#047857",
    )
    draw_box(
        ax, 0.462, 0.630, 0.216, 0.112,
        "Дедупликация + агрегация",
        "Косинус 0.90 + Set Transformer\nили Gated MIL (затухание)",
        fc="#D1FAE5", ec="#047857",
    )

    # Branch 1C (bottom row): 12 Volatility/Macro -> HAR scale module (feeds Denormalization cleanly without any arrow crossings!)
    draw_box(
        ax, 0.032, 0.482, 0.275, 0.112,
        "12 факторов волатильности и макро",
        "Паркинсон, Гарман–Класс, полудисперсия,\nиндекс VIX (без пооконного выравнивания)",
        fc="#FFF7ED", ec="#EA580C",
    )
    draw_box(
        ax, 0.352, 0.482, 0.326, 0.112,
        "Асимметричный HAR-модуль масштаба",
        r"Каузальный множитель $g_{t,h,k} > 0$" + "\n(сохраняет абсолютный уровень риска)",
        fc="#FFEDD5", ec="#C2410C",
    )

    # Right column inside Band 1: MSGCA -> Raw quantiles (split cleanly: Stage 1 eval vs raw handoff to Stage 2!)
    draw_box(
        ax, 0.718, 0.700, 0.246, 0.178,
        "Слияние MSGCA",
        r"Вентиль $\alpha_0 = 0.05$ + OGM-GE;" + "\n"
        + "фильтр новизны сообщений;\n"
        + "монотонный блок 15 квантилей\n"
        + r"(распределение Стьюдента $\nu_h \in [5, 12]$)",
        fc="#FEF9C3", ec="#B45309",
        sub_fs=7.3,
    )
    draw_box(
        ax, 0.718, 0.482, 0.116, 0.168,
        "Денорма-\nлизация",
        r"$q_{0.05}, q_{0.50}, q_{0.95}$" + "\n"
        + "(некалибр.\nквантили)",
        fc="#DBEAFE", ec="#1D4ED8",
        title_fs=8.4, sub_fs=7.3,
    )
    draw_box(
        ax, 0.848, 0.482, 0.116, 0.168,
        "Оценка\n1-го этапа",
        r"$\sigma$-CQR ($\lambda = 0.75$)" + "\n"
        + "поправка Хоммеля,\n" + r"тест $Z_2$ (отчёт)",
        fc="#FEE2E2", ec="#DC2626",
        title_fs=8.4, sub_fs=7.0,
    )

    # Arrows inside Band 1 (ZERO crossings!)
    draw_arrow(ax, (0.227, 0.834), (0.258, 0.834), color="#1D4ED8")
    draw_arrow(ax, (0.458, 0.834), (0.488, 0.834), color="#1D4ED8")
    draw_arrow(ax, (0.678, 0.822), (0.718, 0.812), color="#B45309")

    draw_arrow(ax, (0.227, 0.686), (0.258, 0.686), color="#047857")
    draw_arrow(ax, (0.433, 0.686), (0.462, 0.686), color="#047857")
    draw_arrow(ax, (0.678, 0.700), (0.718, 0.745), color="#047857")

    draw_arrow(ax, (0.307, 0.538), (0.352, 0.538), color="#C2410C")
    draw_arrow(ax, (0.678, 0.538), (0.718, 0.538), color="#C2410C")

    draw_arrow(ax, (0.776, 0.700), (0.776, 0.650), color="#1D4ED8")
    draw_arrow(ax, (0.834, 0.566), (0.848, 0.566), color="#DC2626", ls="--")

    # =========================================================================
    # INTER-STAGE BRIDGE (raw uncalibrated quantiles -> Stage 2; ZERO double calibration!)
    # =========================================================================
    ax.plot([0.776, 0.776], [0.482, 0.422], color="#0F172A", lw=2.1, zorder=4)
    ax.plot([0.114, 0.776], [0.422, 0.422], color="#0F172A", lw=2.1, zorder=4)
    draw_arrow(ax, (0.114, 0.422), (0.114, 0.332), color="#0F172A", lw=2.1)
    ax.text(
        0.455,
        0.422,
        r"Некалиброванные квантили ($q_{0.05}, q_{0.50}, q_{0.95}$) и оценки масштаба риска ($N = 299$, однократная калибровка на этапе 2)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#0F172A",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F1F5F9", "edgecolor": "#475569", "lw": 1.0},
        zorder=5,
    )

    # =========================================================================
    # BAND 2 (BOTTOM): ЭТАП 2 — КОНФОРМНАЯ ОПТИМИЗАЦИЯ ПОРТФЕЛЯ (N = 299)
    # =========================================================================
    band2 = FancyBboxPatch(
        (0.015, 0.025),
        0.970,
        0.355,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#059669",
        linewidth=1.6,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band2)
    ax.text(
        0.155,
        0.358,
        r"ЭТАП 2. Робастная конформная оптимизация портфеля ($N = 299$ акций, ADR и REIT США, комиссии 5–10 б.п.)",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#047857",
        zorder=2,
    )

    draw_box(
        ax, 0.032, 0.198, 0.165, 0.132,
        "Сглаживание EWMA",
        r"Каузальный фильтр ($\lambda = 0.90$)" + "\n(снижение оборачиваемости\nна 43–56%)",
        fc="#E0F2FE", ec="#0284C7",
        sub_fs=7.1,
    )
    draw_box(
        ax, 0.222, 0.198, 0.175, 0.132,
        "Ковариация Вудбери",
        r"Факторы $K = 10$" + "\n" + r"$\hat\Omega_t = D_t + F_t F_t^\top$" + "\n" + r"$O(N K^2 + K^3)$",
        fc="#E0F2FE", ec="#0284C7",
    )
    draw_box(
        ax, 0.422, 0.198, 0.175, 0.132,
        "Конформный эллипсоид",
        r"ACI с учётом лага $h = 10$," + "\nCVaR-CQR / Exo-ACI\n(покрытие 92.1–96.7%)",
        fc="#FEF3C7", ec="#D97706",
        title_fs=8.9, sub_fs=7.5,
    )
    draw_box(
        ax, 0.622, 0.198, 0.170, 0.132,
        "Гладкий SOCP",
        r"Симплекс $w_{\max} = 5\%$," + "\nштраф Шарбоннье,\nFISTA + Ньютон (4–5 мс)",
        fc="#DCFCE7", ec="#15803D",
    )
    draw_box(
        ax, 0.815, 0.198, 0.150, 0.132,
        "Двойной радиус",
        r"Проекция $r_t^{\mathrm{proj}}$," + "\n" + r"бюджет $\tau_{\mathrm{risk}} \rightarrow c_t^*$" + "\n(покрытие 96.4%)",
        fc="#1E293B", ec="#0F172A", title_col="white", sub_col="#E2E8F0",
    )

    draw_box(
        ax, 0.245, 0.044, 0.545, 0.112,
        "Валидационная адаптация LoRA (Val-1, стратегия Port-5)",
        r"Неявное дифференцирование KKT Вудбери при фиксированном радиусе ($\partial r_{\mathrm{fixed}} / \partial \Delta W \equiv 0$);" + "\n"
        + r"факторный ранг $K = 10$, $\lambda_{\mathrm{real}} = 0.25$ (эффект зависит от базовой модели)",
        fc="#FDF2F8", ec="#BE185D", title_col="#831843", sub_col="#4C0519",
        sub_fs=7.6,
    )

    draw_arrow(ax, (0.197, 0.264), (0.222, 0.264), color="#0284C7")
    draw_arrow(ax, (0.397, 0.264), (0.422, 0.264), color="#0284C7")
    draw_arrow(ax, (0.597, 0.264), (0.622, 0.264), color="#D97706")
    draw_arrow(ax, (0.792, 0.264), (0.815, 0.264), color="#15803D")

    # Feedback loop: SOCP -> LoRA -> EWMA
    draw_arrow(ax, (0.707, 0.198), (0.707, 0.156), color="#BE185D", lw=1.6, ls="--")
    draw_arrow(ax, (0.245, 0.100), (0.114, 0.198), color="#BE185D", lw=1.6, ls="--", rad=-0.22)
    ax.text(
        0.135, 0.080,
        r"Коррекция $\Delta W$" + "\n(строго до теста)",
        ha="center", va="center", fontsize=8.0, color="#9D174D", fontweight="bold",
    )

    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Generated {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
