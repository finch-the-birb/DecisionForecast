"""Wave 5.4 Manuscript Parity, Regression, and GFM/MathJax Audit.

Checks strictly (read-only on manuscripts and docs):
1. Numeric headline & table-cell parity against v2.4.2 rev. R0 SSOT JSONs
   (ADR-024, ADR-025, v242_ensemble_romano_wolf_summary.json,
   t06_v242_head_to_head_lw_tests.json, v241_pit300_survivorship_delta.json,
   and paper/diplom_v3_ru/evidence_pack.json).
2. Regression / legacy leak scan (+0.708, +0.601, Du & Escanciano, Базель III,
   +\\lambda_F \\mathcal{L}_{FZ0}, wrong N=300 claims without historical/pre-drop context).
3. GFM / MathJax lint across Статья_ВАК_К1.md, Диплом_v3.md,
   chapters/01..05_*.md, README.md, README.ru.md.
4. Bibliography 1:1 parity in Диплом_v3.md and Статья_ВАК_К1.md.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK = json.loads((ROOT / "paper/diplom_v3_ru/evidence_pack.json").read_text(encoding="utf-8"))
RW = json.loads((ROOT / "artifacts/runs/v242_ensemble_romano_wolf_summary.json").read_text(encoding="utf-8"))
T06 = json.loads((ROOT / "artifacts/runs/t06_v242_head_to_head_lw_tests.json").read_text(encoding="utf-8"))
PIT = json.loads((ROOT / "artifacts/runs/pit_300/v241_pit300_survivorship_delta.json").read_text(encoding="utf-8"))


def check_mathjax_gfm(path: Path) -> list[str]:
    issues: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    in_code = False
    in_dd = False
    dd_lines: list[int] = []

    forbidden = [
        ("operatorname", r"\\operatorname"),
        ("\\!", r"\\!"),
        ("\\,", r"\\,"),
        ("\\;", r"\\;"),
        ("\\:", r"\\:"),
        ("\\\\[pt]", r"\\\\\[\s*\d"),
    ]
    for idx, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if s == "$$":
            in_dd = not in_dd
            dd_lines.append(idx - 1)
            continue
        if not in_dd:
            if "$$" in ln:
                issues.append(f"{path}:{idx}: shared-line $$: {ln[:90]}")
            # Count unescaped $ outside inline code spans
            ln_nocode = re.sub(r"`[^`]*`", "", ln)
            if ln_nocode.replace(r"\$", "").count("$") % 2 != 0:
                issues.append(f"{path}:{idx}: unbalanced $: {ln[:90]}")
            for m in re.finditer(r"(?<!\\)\$([^$]+?)(?<!\\)\$", ln_nocode):
                if re.search(r"[\}\)\]]_", m.group(1)):
                    issues.append(f"{path}:{idx}: inline }}_ / )_ / ]_: ${m.group(1)[:60]}$")
        for name, pat in forbidden:
            if re.search(pat, re.sub(r"`[^`]*`", "", ln)):
                issues.append(f"{path}:{idx}: forbidden {name}: {ln[:90]}")

    if in_dd:
        issues.append(f"{path}: unclosed $$ block")
    for k in range(0, len(dd_lines), 2):
        o = dd_lines[k]
        if k + 1 >= len(dd_lines):
            break
        c = dd_lines[k + 1]
        if o > 0 and lines[o - 1].strip() != "":
            issues.append(f"{path}:{o+1}: missing blank line before $$")
        if c + 1 < len(lines) and lines[c + 1].strip() != "":
            issues.append(f"{path}:{c+1}: missing blank line after $$")
    return issues


def check_regressions(path: Path) -> list[str]:
    issues: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    # Patterns that must NEVER appear (or flag for manual check)
    hard_bans = [
        ("legacy_+0.708", r"\+0\.708\b"),
        ("legacy_+0.601", r"\+0\.601\b"),
        ("legacy_+0.731", r"\+0\.731\b"),
        ("legacy_0.024727", r"0\.024727"),
        ("du_escanciano_misattr", r"Du\s*(?:&|и|and)\s*Escanciano"),
        ("basel_iii", r"Базел[ьяюе]\s*III|Basel\s*III"),
        ("loss_lambda_F_fz0", r"\\lambda_F\s*\\mathcal\{L\}_\{\s*(?:\\mathrm\{)?FZ0"),
    ]
    for idx, ln in enumerate(lines, 1):
        for name, pat in hard_bans:
            if re.search(pat, ln, re.IGNORECASE):
                issues.append(f"{path}:{idx}: REGRESSION [{name}]: {ln.strip()[:120]}")
    # Flag questionable standalone N=300 claims (note: valid when talking about pre-BSV-exclusion raw top-300 / PIT-300 / 82/300)
    ok_300_ctx = re.compile(
        r"PIT|исходн|до\s+исключен|выбыв|82|BSV|первоначальн|raw|pool|top[- ]?300|300\s*[-–]?\s*акц.*BSV|исключен|ранжир|прежн|непрерывн|continuity|dropped|non-surviv|2015",
        re.IGNORECASE,
    )
    n300_flags = []
    for idx, ln in enumerate(lines, 1):
        if re.search(r"\bN\s*=\s*300\b", ln) and not ok_300_ctx.search(ln):
            n300_flags.append(f"{path}:{idx}: CHECK N=300 context: {ln.strip()[:120]}")
    return issues + n300_flags


def check_required_metrics(path: Path, tokens: list[tuple[str, str]]) -> list[str]:
    text = path.read_text(encoding="utf-8")
    issues: list[str] = []
    for label, tok in tokens:
        if tok not in text:
            issues.append(f"{path}: MISSING [{label}] expected {tok!r}")
    return issues


def check_bib_parity(path: Path) -> tuple[int, list[str]]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"(?m)^##\s+Список литературы\s*$", text)
    if not m:
        return 0, [f"{path}: missing '## Список литературы'"]
    body = text[: m.start()]
    bib = text[m.end() :]
    entries = [re.sub(r"^\d+\.\s+", "", ln.strip()) for ln in bib.splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
    # Also include Приложения after bib if present
    app_m = re.search(r"(?m)^---\s*\n+##\s+Приложения\b", bib)
    if app_m:
        body_ext = body + "\n" + bib[app_m.start() :]
        bib_only = bib[: app_m.start()]
        entries = [re.sub(r"^\d+\.\s+", "", ln.strip()) for ln in bib_only.splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
    else:
        body_ext = body
    uncited = []
    cyr = {
        ("Chernozhukov", "2010"): r"Черножуков[^\n]{0,70}?2010\b",
        ("Acerbi", "2014"): r"Ачерби[^\n]{0,40}?2014\b",
        ("Diebold", "1995"): r"Диболд[^\n]{0,40}?1995\b",
        ("Giacomini", "2006"): r"Джакомини[^\n]{0,40}?2006\b",
        ("Newey", "1994"): r"Ньюи[^\n]{0,30}?1994\b",
        ("Harvey", "1997"): r"Харви[^\n]{0,60}?1997\b",
        ("Kupiec", "1995"): r"Купик",
        ("Christoffersen", "1998"): r"Кристофферсен",
        ("Holm", "1979"): r"Холм",
        ("Parkinson", "1980"): r"Паркинсон",
        ("Garman", "1980"): r"Гарман",
        ("Gneiting", "2007"): r"Гнейтинг",
        ("Koenker", "1978"): r"Кёнкер|Кенкер",
        ("Markowitz", "1952"): r"Марковиц[^\n]{0,30}?1952\b",
        ("DeMiguel", "2009"): r"ДеМигел[^\n]{0,40}?2009\b",
        ("Frank", "1956"): r"Франк[^\n]{0,30}?Вольф[^\n]{0,20}?1956\b",
        ("Beck", "2009"): r"Бек[^\n]{0,30}?Тебул[^\n]{0,20}?2009\b",
        ("Hawkes", "1971"): r"Хоукс[^\n]{0,20}?1971\b",
        ("Bachlechner", "2021"): r"Бахлехнер[^\n]{0,30}?2021\b",
        ("Ledoit", "2008"): r"Ледуа[^\n]{0,30}?Вольф[^\n]{0,20}?2008\b",
        ("Ledoit", "2004"): r"Ледуа[^\n]{0,30}?Вольф[^\n]{0,20}?2004\b",
        ("Rockafellar", "2000"): r"Рокафеллар[^\n]{0,30}?Урясьев[^\n]{0,20}?2000\b",
        ("Hommel", "1983"): r"Хоммел[^\n]{0,30}?1983\b",
        ("Romano", "2005"): r"Романо[^\n]{0,30}?Вольф[^\n]{0,20}?2005\b",
        ("Bailey", "2014"): r"Бейли[^\n]{0,40}?2014\b",
        ("López", "2019"): r"Лопес[^\n]{0,50}?2019\b",
        ("Meucci", "2009"): r"Меуччи[^\n]{0,30}?2009\b",
        ("Shumway", "1997"): r"Шамвей[^\n]{0,30}?1997\b",
        ("Tetlock", "2011"): r"Тетлок[^\n]{0,30}?2011\b",
        ("Glasserman", "2019"): r"Глассерман[^\n]{0,40}?2019\b",
        ("Gârleanu", "2013"): r"Гарляну[^\n]{0,40}?2013\b",
        ("Fleming", "2001"): r"Флеминг[^\n]{0,40}?2001\b",
        ("Fleming", "2003"): r"Флеминг[^\n]{0,40}?2003\b",
        ("Dimitriadis", "2019"): r"Димитриадис[^\n]{0,40}?2019\b",
        ("Elmachtoub", "2022"): r"Эльмахтуб[^\n]{0,40}?2022\b",
        ("Hansen", "2005"): r"Хансен[^\n]{0,30}?Лунде[^\n]{0,20}?2005\b",
    }
    for e in entries:
        mm = re.match(r"^([A-Za-zÀ-ÿ\-\x27]+).*?\((\d{4}[a-z]?)\)", e)
        if not mm:
            uncited.append(f"UNPARSEABLE: {e[:60]}")
            continue
        auth, yr = mm.group(1), mm.group(2)
        pat = re.compile(re.escape(auth) + r"[^\n]{0,70}?" + re.escape(yr) + r"\b")
        cpat = cyr.get((auth, yr))
        if not pat.search(body_ext) and not (cpat and re.search(cpat, body_ext)):
            uncited.append(f"{auth} ({yr})")
    return len(entries), [f"{path}: uncited bib entries: {uncited}"] if uncited else []


def main() -> int:
    v = PACK["v242"]
    s1a = v["stage1_table1a_c299"]
    s1b = v["stage1_table1b_tier_r2_3s"]
    s2t2 = v["stage2_table2_c299"]
    s2ood = v["stage2_table3a2_ood53c1"]
    bm_c = v["stage2_c299_benchmarks"]
    bm_o = v["stage2_ood53c1_benchmarks"]
    abs_d = PIT["survivorship"]["abs_delta"]
    assert abs(abs_d - 8.938591834255216e-06) < 1e-12

    # Required v2.4.2 rev. R0 SSOT tokens across all 3 primary deliverables
    ssot_tokens = [
        ("N=299", "299"),
        ("PatchTST+MSGCA CalCRPS", f"{s1a['patchtst_msgca']['cal_crps']['mean']:.5f}"),
        ("PatchTST+MSGCA FZ0_h1", f"{s1a['patchtst_msgca']['cal_fz0_h1']['mean']:.4f}"),
        ("TimeMixer+MSGCA CalCRPS", f"{s1a['timemixer_msgca']['cal_crps']['mean']:.5f}"),
        ("r2_timexer_msgca CalCRPS", f"{s1b['r2_timexer_msgca']['cal_crps']['mean']:.5f}"),
        ("LW-Cap c299 SR5", f"{bm_c['ledoit_wolf_min_var_capped']['net_sharpe']:+.4f}"),
        ("1/N c299 SR5", f"{bm_c['equal_weight_1_n']['net_sharpe']:+.4f}"),
        ("GARCH-X EWMA090 P3 SR5", f"{s2t2['v242_c299_garch_x_static_ewma090']['p3_sr5']['mean']:+.4f}"),
        ("r2_timexer_msgca EWMA090 P3 SR5", f"{s2t2['v242_c299_r2_timexer_msgca_static_ewma090_3s']['p3_sr5']['mean']:+.4f}"),
        ("TimeMixer+MSGCA EWMA090 P3 SR5", f"{s2t2['v242_c299_timemixer_msgca_static_ewma090_5s']['p3_sr5']['mean']:+.4f}"),
        ("r2_timexer_msgca base P3 SR5", f"{s2t2['v242_c299_r2_timexer_msgca_base_3s']['p3_sr5']['mean']:+.4f}"),
        ("OOD 1/N SR5", f"{bm_o['equal_weight_1_n']['net_sharpe']:+.4f}"),
        ("OOD 1/N MDD", f"{100 * bm_o['equal_weight_1_n']['max_drawdown']:.2f}%"),
        ("OOD LW-Cap SR5", f"{bm_o['ledoit_wolf_min_var_capped']['net_sharpe']:+.4f}"),
        ("OOD LW-Cap MDD", f"{100 * bm_o['ledoit_wolf_min_var_capped']['max_drawdown']:.2f}%"),
        ("OOD TimeMixer EWMA090 P4 SR5", f"{s2ood['v242_ood53c1_timemixer_msgca_static_ewma090_3s']['p4_sr5']['mean']:+.4f}"),
        ("OOD T3 EWMA090 P3 SR5", f"{s2ood['v242_ood53c1_t3_static_ewma090_3s']['p3_sr5']['mean']:+.4f}"),
        ("OOD T3 EWMA090 P4 MDD", f"{100 * s2ood['v242_ood53c1_t3_static_ewma090_3s']['p4_mdd5']['mean']:.2f}%"),
        ("PIT-300 abs_delta 8.94", "8.94"),
    ]

    all_issues: list[str] = []

    print("=== A. SSOT Numeric Parity ===")
    for p in (
        ROOT / "paper/vak_k1_ru/Статья_ВАК_К1.md",
        ROOT / "paper/diplom_v3_ru/Диплом_v3.md",
        ROOT / "README.md",
    ):
        iss = check_required_metrics(p, ssot_tokens)
        print(f"  {p}: {len(ssot_tokens) - len(iss)}/{len(ssot_tokens)} matched")
        all_issues.extend(iss)

    print("\n=== B. Cross-Check Full Key Tables vs RW Summary ===")
    # Spot-verify exact ADR-024 Table 2 + OOD Table 3A-2 cells in Диплом_v3.md
    extra_diplom_checks = []
    for gk in (
        "v241_c299_timemixer_msgca_5s",
        "v242_c299_timemixer_msgca_static_ewma090_5s",
        "v242_c299_r2_timexer_msgca_base_3s",
        "v242_c299_r2_timexer_msgca_static_ewma090_3s",
        "v241_c299_garch_x",
        "v242_c299_garch_x_static_ewma090",
        "v241_c299_patchtst_msgca_5s",
        "v242_c299_patchtst_msgca_static_ewma090_5s",
        "v242_c299_patchtst_msgca_nested_5s",
        "v242_c299_timemixer_msgca_nested_5s",
        "v241_c299_garch_x_nested",
    ):
        g = RW["groups"][gk]["portfolios"]
        pg = RW["cross_family_pools"]["c299_table2_p3"]["per_group"][gk]
        for label, val in (
            (f"{gk}.P3_SR5", f"{g['Port-3']['5bps']['net_sharpe']['mean']:+.4f}"),
            (f"{gk}.P4_SR5", f"{g['Port-4']['5bps']['net_sharpe']['mean']:+.4f}"),
            (f"{gk}.DSR_corr", f"{pg['dsr_cross_corr']:.3f}"),
            (f"{gk}.p_RW", f"{pg['p_rw_joint']:.4f}"),
        ):
            extra_diplom_checks.append((label, val))
    # Verify T06 head-to-head exact check: T3 c299 t2fix_b050 vs static_ewma090
    t3_t2 = T06["survivor_299"]["t3_msgca_surprise_3s"]["t2fix_b050"]["portfolios"]["Port-3"]["5bps"]["net_sharpe_mean"]
    extra_diplom_checks.append(("T3.c299.t2fix_b050.P3_SR5", f"{t3_t2:+.4f}"))
    d_iss = check_required_metrics(ROOT / "paper/diplom_v3_ru/Диплом_v3.md", extra_diplom_checks)
    print(f"  Диплом_v3.md deep Table 2/T06/Pool cells: {len(extra_diplom_checks) - len(d_iss)}/{len(extra_diplom_checks)} matched")
    all_issues.extend(d_iss)

    print("\n=== C. Legacy / Regression Leak Scan ===")
    for p in (
        ROOT / "paper/vak_k1_ru/Статья_ВАК_К1.md",
        ROOT / "paper/diplom_v3_ru/Диплом_v3.md",
        ROOT / "README.md",
    ):
        iss = check_regressions(p)
        print(f"  {p}: {len(iss)} issues")
        all_issues.extend(iss)

    print("\n=== D. GFM / MathJax Lint ===")
    mj_targets = [
        ROOT / "paper/vak_k1_ru/Статья_ВАК_К1.md",
        ROOT / "paper/diplom_v3_ru/Диплом_v3.md",
        *sorted((ROOT / "paper/diplom_v3_ru/chapters").glob("0*.md")),
        ROOT / "README.md",
        ROOT / "README.ru.md",
    ]
    for p in mj_targets:
        iss = check_mathjax_gfm(p)
        print(f"  {p}: {len(iss)} issues")
        all_issues.extend(iss)

    print("\n=== E. Bibliography 1:1 Parity ===")
    for p in (ROOT / "paper/vak_k1_ru/Статья_ВАК_К1.md", ROOT / "paper/diplom_v3_ru/Диплом_v3.md"):
        n_refs, iss = check_bib_parity(p)
        print(f"  {p}: {n_refs} refs, {len(iss)} issues")
        all_issues.extend(iss)

    if all_issues:
        print(f"\nFAILED ({len(all_issues)} total findings):")
        for x in all_issues[:80]:
            print("  -", x)
        if len(all_issues) > 80:
            print(f"  ... and {len(all_issues) - 80} more")
        return 1
    print("\nALL WAVE 5.4 PARITY, REGRESSION, MATHJAX & BIB CHECKS PASSED (0 discrepancies)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
