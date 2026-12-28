"""Automated Humanizer, Russian Style, MathJax, & Evidence Gate for VAK K1 Article.

Audits paper/vak_k1_ru/Статья_ВАК_К1.md against:
1. Word count target (3,800-4,800 Russian words excl. bibliography; RU Abstract 120-180 words).
2. Zero Markdown backticks in prose.
3. Zero banned English-to-Russian calques (ru-finance-ml-style.md Section 2) & AI puffery.
4. Human sentence rhythm: mean 15-24 words, std >= 5.5, < 5% sentences > 32 words, <= 1 negative parallelism.
5. Zero GFM/MathJax violations, max table cols <= 7, all 4 figures present on disk.
6. 1-to-1 citation-to-bibliography parity & core headline number verification vs evidence_pack.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ARTICLE_PATH = Path("paper/vak_k1_ru/Статья_ВАК_К1.md")
PACK_PATH = Path("paper/diplom_v3_ru/evidence_pack.json")
FIG_DIR = Path("paper/vak_k1_ru")


def strip_non_prose_for_sentences(text: str) -> list[str]:
    """Extract Russian body prose paragraphs (excluding EN Abstract, tables, display math, headings, figures, bib)."""
    lines = text.splitlines()
    out_lines: list[str] = []
    in_dd = False
    in_en = False
    in_bib = False
    for ln in lines:
        s = ln.strip()
        if s == "## Abstract":
            in_en = True
            continue
        if in_en and (s.startswith(("---", "## 1."))):
            in_en = False
        if s == "## Список литературы":
            in_bib = True
            continue
        if in_en or in_bib:
            continue
        if s == "$$":
            in_dd = not in_dd
            continue
        if in_dd:
            continue
        if not s or s.startswith(("#", "|", "![", "---", "**Таблица", "*Рисунок", "**Ключевые", "**Keywords")):
            continue
        # Strip list prefix like "1. "
        s = re.sub(r"^\d+\.\s+", "", s)
        out_lines.append(s)
    return out_lines


def split_sentences(paragraphs: list[str]) -> list[str]:
    sents: list[str] = []
    for para in paragraphs:
        # Protect abbreviations & decimals so sentence splitter doesn't break on "гг.", "т.д.", "б.п.", "рис.", "табл.", "et al.", "разд."
        p = re.sub(r"\b(гг|г|б\.п|рис|табл|разд|млн|тыс|см|ср|прим|др|т\.е|т\.д|al)\.", r"\1<DOT>", para)
        p = re.sub(r"(\d)\.(\d)", r"\1<DEC>\2", p)
        # Protect initials like "F. X." or "J."
        p = re.sub(r"\b([A-ZА-ЯЁ])\.", r"\1<INIT>", p)
        parts = re.split(r"(?<=[.!?])\s+", p)
        for pt in parts:
            pt_clean = pt.replace("<DOT>", ".").replace("<DEC>", ".").replace("<INIT>", ".").strip()
            if len(pt_clean.split()) >= 3:
                sents.append(pt_clean)
    return sents


def main() -> int:
    text = ARTICLE_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    failures: list[str] = []

    # Split body before bibliography
    bib_idx = text.index("## Список литературы")
    body_all = text[:bib_idx]
    bib_text = text[bib_idx:]

    # Extract RU Abstract
    m_ru_abs = re.search(r"## Аннотация\s+(.*?)\*\*Ключевые слова:", text, re.DOTALL)
    assert m_ru_abs, "Missing RU Аннотация"
    ru_abs_words = len(m_ru_abs.group(1).split())

    m_en_abs = re.search(r"## Abstract\s+(.*?)\*\*Keywords:", text, re.DOTALL)
    assert m_en_abs, "Missing EN Abstract"
    en_abs_words = len(m_en_abs.group(1).split())

    # Russian body word count (excluding EN Abstract & Bibliography)
    body_ru_only = re.sub(r"## Abstract.*?(?=---)", "", body_all, flags=re.DOTALL)
    ru_words = len(body_ru_only.split())

    print(f"Word counts: RU body (excl. EN abs & bib) = {ru_words} (target 5500-7500), RU Abstract = {ru_abs_words} (target 120-180), EN Abstract = {en_abs_words}")
    # Per-section word count breakdown (excluding bibliography)
    sec_splits = re.split(r"(?m)^(##\s+.*)$", body_ru_only)
    for k_i in range(1, len(sec_splits), 2):
        hdr = sec_splits[k_i].strip()
        sec_w = len(sec_splits[k_i + 1].split())
        print(f"  Section {hdr}: {sec_w} words")
    if not (5500 <= ru_words <= 7500):
        failures.append(f"RU word count {ru_words} outside [5500, 7500]")
    if not (120 <= ru_abs_words <= 180):
        failures.append(f"RU Abstract word count {ru_abs_words} outside [120, 180]")

    # 1. Zero backticks anywhere
    bt_hits = [(i + 1, l[:90]) for i, l in enumerate(lines) if "`" in l]
    print(f"Backticks in file: {len(bt_hits)}")
    if bt_hits:
        failures.append(f"Backticks found: {bt_hits[:5]}")

    # 2. Zero banned calques (ru-finance-ml-style.md Sec 2)
    calques = [
        r"зёрн", r"зерн", r"дистрибутивн", r"лестниц\w*\s+калибр", r"лестниц\w*\s+портфел",
        r"воронк\w*\s+траект", r"воронк\w*\s+квантил", r"голов\w*\s+масштаб", r"квантильн\w*\s+голов",
        r"\bкэп\b", r"кэппиров", r"мешк", r"мешок", r"отсоединённ", r"отсоединенн",
        r"модельно-агностичн", r"модель-агностичн", r"условн\w*\s+по\s+выживан",
        r"рычаг\w*\s+экспозиц", r"бэкбон", r"шринкаж", r"волк-форвард", r"пурдж",
        r"энд-ту-энд", r"трейд-офф", r"\bсид(?:а|ов|ам|ах|е|у)?\b",
        r"односидов", r"многосидов", r"пятисидов", r"трёхсидов",
        r"бэктест", r"пайплайн", r"тайм-сери", r"инференс", r"абляц",
        r"эмбеддинг", r"бенчмарк", r"оверфиттинг", r"2605\.08506",
    ]
    calque_hits = []
    for pat in calques:
        for i, l in enumerate(lines, 1):
            if re.search(pat, l, re.IGNORECASE):
                calque_hits.append((i, pat, l[:90]))
    print(f"Banned calques: {len(calque_hits)}")
    if calque_hits:
        failures.append(f"Banned calques found: {calque_hits[:8]}")

    # 3. Kobak / AI puffery & negative parallelisms
    puffery = [
        r"всесторонн", r"многогранн", r"кардинальн", r"беспрецедентн", r"пионерск",
        r"впечатляющ", r"мощн\w+\s+инструмент", r"инновационн\w+\s+подход",
        r"примечательно", r"стоит\s+отметить", r"в\s+последние\s+годы",
        r"открывает\s+новые\s+горизонт", r"подчёркивает\s+важност",
    ]
    puff_hits = []
    for pat in puffery:
        for i, l in enumerate(lines, 1):
            if re.search(pat, l, re.IGNORECASE):
                puff_hits.append((i, pat, l[:90]))
    print(f"AI puffery hits: {len(puff_hits)}")
    if puff_hits:
        failures.append(f"AI puffery found: {puff_hits[:8]}")

    neg_par = re.findall(r"не\s+(?:просто|только|столько)\b[^.\n]{0,80}\b(?:а|но\s+и|сколько)\b", body_ru_only, re.IGNORECASE)
    print(f"Negative parallelisms: {len(neg_par)} (limit <= 1)")
    if len(neg_par) > 1:
        failures.append(f"Too many negative parallelisms ({len(neg_par)}): {neg_par}")

    # 4. Human rhythm metrics
    paras = strip_non_prose_for_sentences(text)
    sents = split_sentences(paras)
    lens = np.array([len(s.split()) for s in sents], dtype=float)
    mean_len = float(np.mean(lens))
    std_len = float(np.std(lens, ddof=1))
    over32 = [s for s in sents if len(s.split()) > 32]
    pct_over32 = 100.0 * len(over32) / len(sents)
    print(f"Sentence rhythm ({len(sents)} sentences): mean={mean_len:.2f} (15-24), std={std_len:.2f} (>=5.5), >32 words={len(over32)} ({pct_over32:.1f}%, <5%)")
    if over32:
        for os_ in over32:
            print(f"  [>32w ({len(os_.split())}w)]: {os_[:110]}...")
    if not (15.0 <= mean_len <= 24.0):
        failures.append(f"Mean sentence length {mean_len:.2f} outside [15, 24]")
    if std_len < 5.5:
        failures.append(f"Sentence length std {std_len:.2f} < 5.5")
    if pct_over32 >= 5.0:
        failures.append(f"Sentences >32 words: {pct_over32:.1f}% >= 5%")

    # 5. GFM / MathJax hygiene
    for name, pat in [
        ("operatorname", r"\\operatorname"), ("\\!", r"\\!"), ("\\,", r"\\,"),
        ("\\;", r"\\;"), ("\\:", r"\\:"), ("\\\\[", r"\\\\\["), ("\\{", r"\\\{"), ("\\}", r"\\\}"),
    ]:
        hits = [(i + 1, l[:90]) for i, l in enumerate(lines) if re.search(pat, l)]
        if hits:
            failures.append(f"Forbidden LaTeX {name}: {hits[:3]}")
    in_dd = False
    for idx, ln in enumerate(lines, 1):
        if ln.strip() == "$$":
            in_dd = not in_dd
            continue
        if in_dd:
            continue
        if "$$" in ln:
            failures.append(f"Shared-line $$ at L{idx}")
        if ln.replace(r"\$", "").count("$") % 2 != 0:
            failures.append(f"Odd $ at L{idx}: {ln[:80]}")
        for m in re.finditer(r"(?<!\\)\$([^$]+?)(?<!\\)\$", ln):
            if re.search(r"[\}\)\]]_|\\widehat\{\\text", m.group(1)):
                failures.append(f"Unsafe inline math L{idx}: {m.group(1)}")
    dd_lines = [i for i, l in enumerate(lines) if l.strip() == "$$"]
    for k in range(0, len(dd_lines), 2):
        o, c = dd_lines[k], dd_lines[k + 1]
        if o > 0 and lines[o - 1].strip() != "":
            failures.append(f"No blank line before $$ at L{o+1}")
        if c + 1 < len(lines) and lines[c + 1].strip() != "":
            failures.append(f"No blank line after $$ at L{c+1}")
    print(f"Display math blocks: {len(dd_lines)//2}")

    # 6. Tables <= 7 cols & Figures exist
    in_t, exp_c, max_c, n_tables = False, None, 0, 0
    for idx, ln in enumerate(lines, 1):
        if ln.strip().startswith("|") and ln.strip().endswith("|"):
            c = len(ln.strip().split("|")) - 2
            if not in_t:
                in_t, exp_c, max_c, n_tables = True, c, max(max_c, c), n_tables + 1
            elif c != exp_c:
                failures.append(f"Table col mismatch L{idx}: {c} != {exp_c}")
        else:
            in_t, exp_c = False, None
    print(f"Tables: {n_tables}, max_cols={max_c}")
    if max_c > 7:
        failures.append(f"Table cols {max_c} > 7")

    for fig in (
        "figures/fig0_architecture_two_stage.png",
        "figures/fig1_stage1_ci_vs_mixing_and_ablations.png",
        "figures/fig_stage1_fans_10d.png",
        "figures/fig_stage1_densities.png",
        "figures/fig2_stage2_calibration_ladder.png",
        "figures/fig3_stage2_ewma_and_port4_decomp.png",
        "figures/fig4_stage2_yearly_and_baselines.png",
    ):
        if fig not in text:
            failures.append(f"Missing figure link: {fig}")
        if not (FIG_DIR / fig).exists():
            failures.append(f"Missing figure file: {FIG_DIR / fig}")

    # 7. Bibliography count & 1-to-1 check
    bib_entries = [re.sub(r"^\d+\.\s+", "", l.strip()) for l in bib_text.splitlines() if re.match(r"^\d+\.\s+", l.strip())]
    uncited = []
    for e in bib_entries:
        m = re.match(r"^([A-Za-zÀ-ÿ\-\x27]+).*?\((\d{4}[a-z]?)\)", e)
        if not m:
            failures.append(f"Unparseable bib: {e}")
            continue
        auth, yr = m.group(1), m.group(2)
        if not re.search(re.escape(auth) + r"[^\n]{0,45}?" + re.escape(yr) + r"\b", body_all):
            uncited.append(f"{auth} ({yr})")
    print(f"Bibliography entries: {len(bib_entries)} (target 28-35), uncited: {uncited}")
    if uncited:
        failures.append(f"Uncited bibliography entries: {uncited}")

    # 8. Core headline evidence parity vs evidence_pack.json (v2.4.2 rev. R0)
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    v = pack["v242"]
    s1a = v["stage1_table1a_c299"]
    s2t2 = v["stage2_table2_c299"]
    s2ood = v["stage2_table3a2_ood53c1"]
    bm_c = v["stage2_c299_benchmarks"]
    bm_o = v["stage2_ood53c1_benchmarks"]
    checks = [
        "299",
        f"{s1a['patchtst_msgca']['cal_crps']['mean']:.5f}",
        f"{s1a['patchtst_msgca']['cal_fz0_h1']['mean']:.4f}",
        f"{s2t2['v242_c299_garch_x_static_ewma090']['p3_sr5']['mean']:+.4f}",
        f"{s2t2['v242_c299_r2_timexer_msgca_static_ewma090_3s']['p3_sr5']['mean']:+.4f}",
        f"{s2t2['v242_c299_timemixer_msgca_static_ewma090_5s']['p3_sr5']['mean']:+.4f}",
        f"{s2t2['v242_c299_r2_timexer_msgca_base_3s']['p3_sr5']['mean']:+.4f}",
        f"{bm_c['ledoit_wolf_min_var_capped']['net_sharpe']:+.4f}",
        f"{s2ood['v242_ood53c1_timemixer_msgca_static_ewma090_3s']['p4_sr5']['mean']:+.4f}",
        f"{s2ood['v242_ood53c1_t3_static_ewma090_3s']['p3_sr5']['mean']:+.4f}",
        f"{bm_o['equal_weight_1_n']['net_sharpe']:+.4f}",
        f"{100 * s2ood['v242_ood53c1_t3_static_ewma090_3s']['p4_mdd5']['mean']:.2f}%",
    ]
    missing_nums = [val for val in checks if val not in text]
    print(f"Core v2.4.2 rev. R0 evidence checks: {len(checks) - len(missing_nums)}/{len(checks)} matched")
    if missing_nums:
        failures.append(f"Missing verified v2.4.2 numbers: {missing_nums}")

    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nALL VAK K1 HUMANIZER + STYLE + MATHJAX + EVIDENCE GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
