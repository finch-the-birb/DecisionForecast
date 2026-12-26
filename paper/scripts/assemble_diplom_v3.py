"""Assemble paper/diplom_v3_ru/Диплом_v3.md with strict 1:1 verified bibliography and full QA gates."""

from __future__ import annotations

import re
from pathlib import Path

EXTRA_VERIFIED_BIB = [
    "Agrawal, A., Amos, B., Barratt, S., Boyd, S., Diamond, S., & Kolter, J. Z. (2019). Differentiable convex optimization layers. In *Advances in Neural Information Processing Systems (NeurIPS)*, 32.",
    "Amos, B., & Kolter, J. Z. (2017). OptNet: Differentiable optimization as a layer in neural networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 136–145.",
    "Amos, B., Xu, L., & Kolter, J. Z. (2017). Input convex neural networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 146–155.",
    "Bachlechner, T., Majumder, B. P., Mao, H., Cottrell, G., & McAuley, J. (2021). ReZero is all you need: Fast convergence at large depth. In *Proceedings of the 37th Conference on Uncertainty in Artificial Intelligence (UAI)*, PMLR 161, 1352–1361.",
    "Beck, A., & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging Sciences*, 2(1), 183–202.",
    "Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1997). Deterministic edge-preserving regularization in computed imaging. *IEEE Transactions on Image Processing*, 6(2), 298–311.",
    "Chenreddy, A., & Delage, E. (2024). End-to-end conditional robust optimization (ECRO). In *Proceedings of the 40th Conference on Uncertainty in Artificial Intelligence (UAI)*, arXiv:2403.04670.",
    "DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *The Review of Financial Studies*, 22(5), 1915–1953.",
    "Elmachtoub, A. N., & Grigas, P. (2022). Smart \"Predict, then Optimize\". *Management Science*, 68(1), 9–26.",
    "Frank, M., & Wolfe, P. (1956). An algorithm for quadratic programming. *Naval Research Logistics Quarterly*, 3(1–2), 95–110.",
    "Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.",
    "Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83–90.",
    "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*.",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems (NeurIPS)*, 30.",
    "Klein, M., Bethune, L., Ndiaye, E., & Cuturi, M. (2025). Multivariate conformal prediction using optimal transport. *arXiv preprint arXiv:2502.03609*.",
    "Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *The Journal of Derivatives*, 3(2), 73–84.",
    "Ledoit, O., & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *The Journal of Portfolio Management*, 30(4), 110–119.",
    "Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859.",
    "Markowitz, H. (1952). Portfolio selection. *The Journal of Finance*, 7(1), 77–91.",
    "Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *The Review of Economic Studies*, 61(4), 631–653.",
    "Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.",
    "Spinu, F. (2013). An algorithm for computing risk parity weights. *SSRN Working Paper 2297383*.",
    "Thurin, G., Nadjahi, K., & Boyer, C. (2025). Optimal transport-based conformal prediction. *arXiv preprint arXiv:2501.18991*.",
    "Yeh, C., Christianson, N., Wu, A., Wierman, A., & Yue, Y. (2025). End-to-end conformal calibration for optimization under uncertainty. *Transactions on Machine Learning Research (TMLR)*, 12/2025.",
]


def load_base_bib() -> list[str]:
    rep_lines = Path("docs/report/Отчет_QR.md").read_text(encoding="utf-8").splitlines()
    bs = next(i for i, l in enumerate(rep_lines) if l.strip() == "## 9. Список литературы")
    be = next(i for i, l in enumerate(rep_lines) if l.strip().startswith("## Приложения"))
    return [
        re.sub(r"^\d+\.\s+", "", l.strip())
        for l in rep_lines[bs:be]
        if re.match(r"^\d+\.\s+", l.strip())
    ]


def strip_hr(s: str) -> str:
    s = re.sub(r"^(---\s*\n)+", "", s.strip())
    s = re.sub(r"(\n---\s*)+$", "", s.strip())
    return s.strip()


def demote_headings(s: str) -> str:
    """Shift Markdown headings down by 1 level (# -> ##, ## -> ###, ### -> ####)."""
    out = []
    for ln in s.splitlines():
        if re.match(r"^#{1,5}\s+", ln):
            out.append("#" + ln)
        else:
            out.append(ln)
    return "\n".join(out)


def main() -> None:
    ch_dir = Path("paper/diplom_v3_ru/chapters")
    c1 = strip_hr((ch_dir / "01_intro_ch1_lit.md").read_text(encoding="utf-8"))
    c2 = demote_headings(strip_hr((ch_dir / "02_ch2_stage1_method.md").read_text(encoding="utf-8")))
    c3 = demote_headings(strip_hr((ch_dir / "03_ch3_stage1_exp.md").read_text(encoding="utf-8")))
    c4 = demote_headings(strip_hr((ch_dir / "04_ch4_stage2_socp.md").read_text(encoding="utf-8")))
    c5_full = demote_headings(strip_hr((ch_dir / "05_ch5_stage2_exp_concl.md").read_text(encoding="utf-8")))

    # Split Chapter 5 + Заключение from Приложение А/Б so Список литературы sits cleanly before Приложения
    app_m = re.search(r"^##\s+Приложение\s+А\b", c5_full, re.MULTILINE)
    if app_m:
        c5_main = strip_hr(c5_full[: app_m.start()])
        c5_app_body = demote_headings(strip_hr(c5_full[app_m.start() :]))
        c5_app = "## Приложения\n\n" + c5_app_body
    else:
        c5_main = c5_full
        c5_app = ""

    body_for_bib = f"{c1}\n\n{c2}\n\n{c3}\n\n{c4}\n\n{c5_main}\n\n{c5_app}"

    # Merge base verified bib + extra verified Stage 2/Level 3 bib, deduplicating by (first_author, year)
    pool: dict[tuple[str, str], str] = {}
    for entry in load_base_bib() + EXTRA_VERIFIED_BIB:
        m = re.match(r"^([A-Za-zÀ-ÿ\-\x27]+).*?\((\d{4}[a-z]?)\)", entry)
        assert m, f"Cannot parse bib entry: {entry}"
        key = (m.group(1), m.group(2))
        # Keep both Amos & Kolter (2017) and Amos, Xu & Kolter (2017) separately!
        if key == ("Amos", "2017"):
            key = ("Amos_Xu" if "Xu" in entry[:30] else "Amos_Kolter", "2017")
        pool[key] = entry

    # Cyrillic transliteration aliases for authors cited in Russian prose
    cyrillic_aliases = {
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
    }

    kept: list[str] = []
    for key, entry in sorted(pool.items(), key=lambda kv: kv[1].lower()):
        surn = "Amos" if key[0].startswith("Amos") else key[0]
        yr = key[1]
        if key[0] == "Amos_Xu":
            pat = re.compile(r"Amos,\s*Xu\s*&\s*Kolter[^\n]{0,20}2017\b")
        elif key[0] == "Amos_Kolter":
            pat = re.compile(r"Amos\s*&\s*Kolter[^\n]{0,20}2017\b")
        else:
            pat = re.compile(re.escape(surn) + r"[^\n]{0,70}?" + re.escape(yr) + r"\b")
        cyr_pat = cyrillic_aliases.get(key)
        if pat.search(body_for_bib) or (cyr_pat and re.search(cyr_pat, body_for_bib)):
            kept.append(entry)

    bib_md = "## Список литературы\n\n" + "\n".join(f"{i}. {e}" for i, e in enumerate(kept, 1))

    parts = [c1, c2, c3, c4, c5_main, bib_md]
    if c5_app:
        parts.append(c5_app)
    assembled = "\n\n---\n\n".join(parts) + "\n"

    out_path = Path("paper/diplom_v3_ru/Диплом_v3.md")
    out_path.write_text(assembled, encoding="utf-8")

    # Full QA Gate
    lines = assembled.splitlines()
    words = len(assembled.split())
    print(f"Assembled {out_path}: {len(lines)} lines, {words} words, {len(kept)} bibliography entries")

    # 1. GFM / MathJax checks
    for name, pat in [
        ("operatorname", r"\\operatorname"),
        ("\\!", r"\\!"),
        ("\\,", r"\\,"),
        ("\\;", r"\\;"),
        ("\\:", r"\\:"),
        ("\\\\[", r"\\\\\["),
        ("\\{", r"\\\{"),
        ("\\}", r"\\\}"),
    ]:
        hits = [(i + 1, l[:100]) for i, l in enumerate(lines) if re.search(pat, l)]
        assert not hits, f"Forbidden LaTeX {name} found: {hits[:5]}"

    in_dd = False
    for idx, ln in enumerate(lines, 1):
        if ln.strip() == "$$":
            in_dd = not in_dd
            continue
        if in_dd:
            continue
        assert "$$" not in ln, f"Shared-line $$ at L{idx}: {ln[:100]}"
        assert ln.replace(r"\$", "").count("$") % 2 == 0, f"Unbalanced $ at L{idx}: {ln[:100]}"
        for m in re.finditer(r"(?<!\\)\$([^$]+?)(?<!\\)\$", ln):
            assert not re.search(r"[\}\)\]]_|\\widehat\{\\text", m.group(1)), f"Unsafe inline math L{idx}: {m.group(1)}"
    assert not in_dd, "Unclosed $$ block!"

    dd_lines = [i for i, l in enumerate(lines) if l.strip() == "$$"]
    for k in range(0, len(dd_lines), 2):
        o, c = dd_lines[k], dd_lines[k + 1]
        assert o == 0 or lines[o - 1].strip() == "", f"Missing blank line before $$ at L{o + 1}"
        assert c + 1 == len(lines) or lines[c + 1].strip() == "", f"Missing blank line after $$ at L{c + 1}"
    print(f"1. GFM + MathJax gate ({len(dd_lines)//2} display blocks): PASS")

    # 2. Tables max cols <= 7
    in_t, exp_c, max_c, t_list = False, None, 0, []
    for idx, ln in enumerate(lines, 1):
        if ln.strip().startswith("|") and ln.strip().endswith("|"):
            c = len(ln.strip().split("|")) - 2
            if not in_t:
                in_t, exp_c, max_c = True, c, max(max_c, c)
                t_list.append((idx, c))
            else:
                assert c == exp_c, f"Table col mismatch L{idx}: {c} != {exp_c}"
        else:
            in_t, exp_c = False, None
    assert max_c <= 7, f"Table exceeds 7 cols: {t_list}"
    print(f"2. Tables gate ({len(t_list)} tables, max cols={max_c} <= 7): PASS")

    # 3. Banned internal tokens, raw code/snake_case jargon & legacy theory
    banned_ci = [
        "s414", "s415", "s416", "s417", "ewma_full", "pdv_asym", "meanlast", "volmacro",
        "no_exonorm", "L60_t3", "endpoint_only", "paper_clean_300", "patchtst_msgca_v1",
        "timemixer_msgca_v1", "garch_x_frozen", "lgbm_qr_volmacro", "stage2_v21_",
        "stage2_v2_", "stage2_v22_", "GATE-1", "GATE-2", "GATE-3", "TBD", "TODO",
        "8022e8b", "0af7c6a", "52f9fa1",
        "N = 61", "L = 96", "TimeXer M3", "TimeXL", "W1.1", "W1.2", "W2.1", "W2.2",
        "TSBackbone", "EmbeddingProvider", "TextBagAggregator", "FusionModule", "Stage1Output",
        "projected_1d", "risk_only", "shrunk_mu", "quantile_spread", "Val-2_lora", "Val-2_cal",
        "stopgrad", "gradcheck", "Port-3b_funnel", "Port-3c_funnel_cal5", "79 прогонов",
    ]
    for tok in banned_ci:
        hits = [(i + 1, l[:100]) for i, l in enumerate(lines) if re.search(re.escape(tok), l, re.IGNORECASE)]
        assert not hits, f"Banned token {tok!r} found: {hits[:5]}"
    # Case-sensitive short code tokens
    for tok_cs in ("LevC",):
        hits = [(i + 1, l[:100]) for i, l in enumerate(lines) if re.search(r"\b" + re.escape(tok_cs) + r"\b", l)]
        assert not hits, f"Banned token {tok_cs!r} found: {hits[:5]}"
    print("3. Zero banned internal tokens, raw code jargon & legacy tokens: PASS")

    # 4. Zero inline code backticks around plain numbers
    bt_num_hits = []
    for idx, ln in enumerate(lines, 1):
        for m in re.finditer(r"`([+-]?\d+(?:[.,]\d+)?%?)`", ln):
            bt_num_hits.append((idx, m.group(0)))
    assert not bt_num_hits, f"Inline backticks around plain numbers found ({len(bt_num_hits)}): {bt_num_hits[:8]}"
    print("4. Zero inline backticks around plain numbers: PASS")

    # 5. All 4 embedded figures exist on disk and are referenced in assembled text
    expected_figs = [
        "figures/fig1_stage1_ci_vs_mixing_and_ablations.png",
        "figures/fig2_stage2_calibration_ladder.png",
        "figures/fig3_stage2_ewma_and_port4_decomp.png",
        "figures/fig4_stage2_yearly_and_baselines.png",
    ]
    for fig_rel in expected_figs:
        assert fig_rel in assembled, f"Missing figure reference in thesis: {fig_rel}"
        assert (Path("paper/diplom_v3_ru") / fig_rel).exists(), f"Figure file missing on disk: {fig_rel}"
    print(f"5. All {len(expected_figs)} figures embedded & verified on disk: PASS")

    print("ALL AUTOMATED ASSEMBLY & HYGIENE GATES PASSED!")


if __name__ == "__main__":
    main()
