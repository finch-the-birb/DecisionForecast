"""Automated Humanizer, Russian Style, MathJax, & Evidence Gate for VAK K1 Article.

Audits paper/vak_k1_ru/Статья_ВАК_К1.md against:
1. Word count target (3,800-6,200 Russian prose-only words excl. tables, display math, metadata & bibliography; RU Abstract 120-180 words; rendered RU body <= 52,000 chars with spaces).
2. Zero Markdown backticks in prose.
3. Zero banned English-to-Russian calques, internal sprint tags, editorial markers, & AI puffery (ru-finance-ml-style.md Sections 2-4).
4. Human sentence rhythm: mean 15-24 words, std >= 5.5, < 5% sentences > 32 words, <= 1 negative parallelism, <= 5 numbers in RU Abstract, <= 9 numeric tokens per body paragraph.
5. Zero GFM/MathJax violations, max table cols <= 7, all 7 figures present on disk.
6. Bibliography <= 45 entries, 1-to-1 citation-to-bibliography parity, & core headline number verification vs evidence_pack.json.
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


_META_CODE_RE = re.compile(r"^(?:\*\*|\*)?(?:УДК|JEL)(?:\s*[:—–]|\s+\w|\*\*)", re.IGNORECASE)
_META_PLACEHOLDER_RE = re.compile(
    r"^(?:\*\*|\*)?\[(?:Автор|ФИО|Организац|Аффилиац|Место\s+работы|E-?mail|ORCID|Для\s+цитирования|Контакт)",
    re.IGNORECASE,
)


def _is_metadata_line(s: str, before_abstract: bool, before_sec1: bool) -> bool:
    """Return True for VAK header/front-matter metadata lines (УДК, JEL, author/affiliation placeholders)."""
    if not s or s.startswith("#"):
        return False
    if before_abstract:
        return True
    return bool(before_sec1 and (_META_CODE_RE.match(s) or _META_PLACEHOLDER_RE.match(s)))


def strip_non_prose_for_sentences(text: str) -> list[str]:
    """Extract Russian body prose paragraphs (excluding metadata, EN Abstract, tables, display math, headings, figures, bib)."""
    lines = text.splitlines()
    out_lines: list[str] = []
    in_dd = False
    in_en = False
    in_bib = False
    seen_abstract = False
    seen_sec1 = False
    for ln in lines:
        s = ln.strip()
        if s == "## Аннотация":
            seen_abstract = True
            continue
        if s.startswith("## 1."):
            seen_sec1 = True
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
        if _is_metadata_line(s, before_abstract=not seen_abstract, before_sec1=not seen_sec1):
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

    # Russian prose-only word count (excluding EN Abstract, Bibliography, Markdown table rows, and $$ display math blocks)
    body_ru_only = re.sub(r"## Abstract.*?(?=---)", "", body_all, flags=re.DOTALL)

    def _strip_tables_and_math(s: str) -> str:
        out_l: list[str] = []
        in_dd_local = False
        seen_abs_l = False
        seen_s1_l = False
        for ln_local in s.splitlines():
            st = ln_local.strip()
            if st == "## Аннотация":
                seen_abs_l = True
            if st.startswith("## 1."):
                seen_s1_l = True
            if st == "$$":
                in_dd_local = not in_dd_local
                continue
            if in_dd_local:
                continue
            if st.startswith("|") and st.endswith("|"):
                continue
            if _is_metadata_line(st, before_abstract=not seen_abs_l, before_sec1=not seen_s1_l):
                continue
            out_l.append(ln_local)
        return "\n".join(out_l)

    body_ru_prose = _strip_tables_and_math(body_ru_only)
    ru_words = len(body_ru_prose.split())

    # Rendered Russian body character count (with spaces; strip Markdown table separators/pipes/bold/italic/image paths/metadata)
    rendered_lines: list[str] = []
    seen_abs_r = False
    seen_s1_r = False
    for ln_r in body_ru_only.splitlines():
        st_r = ln_r.strip()
        if st_r == "## Аннотация":
            seen_abs_r = True
        if st_r.startswith("## 1."):
            seen_s1_r = True
        if re.match(r"^\|[\s:\-|]+\|$", st_r):
            continue
        if st_r.startswith("![") and "](" in st_r:
            continue
        if st_r in ("---", "$$"):
            continue
        if _is_metadata_line(st_r, before_abstract=not seen_abs_r, before_sec1=not seen_s1_r):
            continue
        cl = st_r.replace("|", " ").replace("**", "").replace("*", "")
        cl = re.sub(r"^#{1,6}\s+", "", cl)
        cl = re.sub(r"\s+", " ", cl).strip()
        if cl:
            rendered_lines.append(cl)
    ru_rendered_chars = len("\n".join(rendered_lines))

    print(
        f"Word counts: RU prose-only (excl. metadata, tables, $$, EN abs & bib) = {ru_words} (target 3800-6200), "
        f"RU rendered body chars = {ru_rendered_chars} (limit <= 52000), "
        f"RU Abstract = {ru_abs_words} (target 120-180), EN Abstract = {en_abs_words}"
    )
    # Per-section prose-only word count breakdown (excluding tables, display math & bibliography)
    sec_splits = re.split(r"(?m)^(##\s+.*)$", body_ru_prose)
    for k_i in range(1, len(sec_splits), 2):
        hdr = sec_splits[k_i].strip()
        sec_w = len(sec_splits[k_i + 1].split())
        print(f"  Section {hdr}: {sec_w} prose words")
    if not (3800 <= ru_words <= 6200):
        failures.append(f"RU prose-only word count {ru_words} outside [3800, 6200]")
    if ru_rendered_chars > 52000:
        failures.append(f"RU rendered body chars {ru_rendered_chars} > 52000")
    if not (120 <= ru_abs_words <= 180):
        failures.append(f"RU Abstract word count {ru_abs_words} outside [120, 180]")

    # 1. Zero backticks anywhere
    bt_hits = [(i + 1, l[:90]) for i, l in enumerate(lines) if "`" in l]
    print(f"Backticks in file: {len(bt_hits)}")
    if bt_hits:
        failures.append(f"Backticks found: {bt_hits[:5]}")

    # 2. Zero banned calques, internal sprint tags & figure anti-calque violations (ru-finance-ml-style.md Sec 2-4)
    calques = [
        # Sec 2: AI calques
        r"зёрн", r"зерн", r"дистрибутивн", r"лестниц\w*\s+калибр", r"лестниц\w*\s+портфел",
        r"воронк\w*\s+траект", r"воронк\w*\s+квантил", r"голов\w*\s+масштаб", r"квантильн\w*\s+голов",
        r"\bкэп\b", r"кэппиров", r"мешк", r"мешок", r"отсоединённ", r"отсоединенн",
        r"модельно-агностичн", r"модель-агностичн", r"условн\w*\s+по\s+выживан",
        r"рычаг\w*\s+экспозиц", r"регулятор\w*\s+плеча", r"бэкбон", r"шринкаж", r"волк-форвард", r"пурдж",
        r"энд-ту-энд", r"трейд-офф", r"\bсид(?:а|ов|ам|ах|е|у)?\b",
        r"односидов", r"многосидов", r"пятисидов", r"трёхсидов",
        r"бэктест", r"пайплайн", r"тайм-сери", r"инференс", r"абляц",
        r"эмбеддинг", r"бенчмарк", r"оверфиттинг", r"бейзлайн", r"даунстрим",
        r"нисходящ\w*\s+задач", r"скор(?:а|ы|ов)?\s+несоответств",
        r"строго\s+правильн\w*\s+скор", r"медвеж\w*\s+стресс", r"бычь\w*\s+ралли",
        r"вневыборочн\w*\s+стресс", r"чист\w*\s+акци", r"запаздывающ\w*\s+ACI",
        r"запаздывающ\w*\s+эллипсоид", r"неуниверсальн\w*\s+уточнен",
        r"сыры\w*\s+квантил", r"сыры\w*\s+кв\.", r"шкал\w*\s+риск", r"шкал\w*\s+\$\\sigma\$",
        r"T4:\s*Заражен", r"вложенн\w*\s+выбор\s+Val-2", r"GARCH-X\s+Nested",
        r"нативн\w*\s+переобучен", r"D[−-]1\s+натив", r"беспереобучен",
        r"вычет\s+r_f", r"терпение\s+5", r"внутрипрогонн", r"чекпойнт",
        r"вдвое\s+режет", r"на\s+Шарп", r"границы\s*\(худш", r"сортировк\w*\s+Черножуков",
        r"2605\.08506",
        # Sec 3: tracker slang & internal sprint IDs
        r"79\s+прогонов", r"104\s+прогона", r"запуск\s+42", r"контрольн\w*\s+сид\s+42",
        r"\bфичи\b", r"\bфичей\b", r"\bлосс\w*\b",
        r"Track\s+06", r"5\.3C-1", r"Tier\s+R1", r"Tier\s+R2",
        r"контур\s+R1", r"контур\s+R2", r"T2\s+прежн",
        r"rev\.\s*R0", r"Rule\s*#1", r"post-R-03",
        r"ProsusAI/finbert", r"Z2\s+NonOv",
        r"Raw\s*/\s*Cal\s+CRPS", r"P3\s+SR5", r"LW-Cap\s+SR",
        r"\bхребет\b", r"TO,\s*%", r"MDD,\s*%", r"Bkt\s+A/B/C",
        # Wave 6 editorial markers & terminology calques
        r"честная\s+проверка", r"честно\s+фиксируются",
        r"честная\s+фальсификация", r"честный\s+тест",
        r"полировк\w*\s+Ньютона", r"контракт\w*\s+передач\w*",
        r"дребезг\w*\s+масштаба", r"не\s+выделяются\s+жирным",
        r"\bшлюз\w*\b",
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

    # 4b. Numeric density gate: RU Abstract <= 5 numbers, body paragraphs <= 9 numeric tokens
    def _count_numeric_tokens(seg: str) -> int:
        # Remove inline math delimiters while keeping numeric literals inside (except citation years like (2024) or standalone 4-digit years)
        cleaned = re.sub(r"\((?:[^)]*?\b(?:19|20)\d{2}[a-z]?\b[^)]*?)\)", " ", seg)
        cleaned = re.sub(r"\b(?:19|20)\d{2}[a-z]?\b", " ", cleaned)
        # Strip LaTeX commands so e.g. \tau_0 or h_1 subscripts aren't double-counted as extra words around numbers
        return len(re.findall(r"(?<![A-Za-zА-Яа-яЁё_])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-zА-Яа-яЁё])", cleaned))

    ru_abs_nums = _count_numeric_tokens(m_ru_abs.group(1))
    print(f"RU Abstract numeric tokens: {ru_abs_nums} (limit <= 5)")
    if ru_abs_nums > 5:
        failures.append(f"RU Abstract has {ru_abs_nums} numeric tokens > 5")

    body_num_violations: list[tuple[int, int, str]] = []
    in_dd_p = False
    in_en_p = False
    in_bib_p = False
    seen_abs_p = False
    seen_s1_p = False
    for idx_p, ln_p in enumerate(lines, 1):
        sp = ln_p.strip()
        if sp == "## Аннотация":
            seen_abs_p = True
            continue
        if sp.startswith("## 1."):
            seen_s1_p = True
        if sp == "## Abstract":
            in_en_p = True
            continue
        if in_en_p and sp.startswith(("---", "## 1.")):
            in_en_p = False
        if sp == "## Список литературы":
            in_bib_p = True
            continue
        if in_en_p or in_bib_p:
            continue
        if sp == "$$":
            in_dd_p = not in_dd_p
            continue
        if in_dd_p:
            continue
        # Skip empty, headings, metadata, table rows, figures, captions, rules, and pure math lines
        if (
            not sp
            or sp.startswith(("#", "|", "![", "---", "**Таблица", "*Рисунок", "Таблица ", "Рисунок ", "**Ключевые", "**Keywords"))
            or _is_metadata_line(sp, before_abstract=not seen_abs_p, before_sec1=not seen_s1_p)
        ):
            continue
        if re.fullmatch(r"\$[^$]+\$[.,;:]?", sp):
            continue
        n_toks = _count_numeric_tokens(sp)
        if n_toks > 9:
            body_num_violations.append((idx_p, n_toks, sp[:90]))
    print(f"Body paragraphs with >9 numeric tokens: {len(body_num_violations)}")
    if body_num_violations:
        for ln_i, cnt_i, prev_i in body_num_violations[:8]:
            print(f"  [L{ln_i}: {cnt_i} nums] {prev_i}...")
        failures.append(f"{len(body_num_violations)} body paragraphs exceed 9 numeric tokens")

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
    print(f"Bibliography entries: {len(bib_entries)} (limit <= 45), uncited: {uncited}")
    if len(bib_entries) > 45:
        failures.append(f"Bibliography has {len(bib_entries)} entries > 45")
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
