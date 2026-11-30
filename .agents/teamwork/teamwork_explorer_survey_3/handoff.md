# Handoff Report — Explorer 3 (Survey: Thesis Text, Theory Notes, Experiment Audit Tables & Reference Solutions)

- **Type:** Hard
- **Author:** `teamwork_explorer_survey_3`
- **Target:** Parent Orchestrator (`b5dd7985-b580-4a49-b905-fa365eaa146a`)
- **Full Analysis Report:** `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_3\analysis.md`

---

## 1. Observation

1. **Directory & Priority Hierarchy (`Articles/`, `articles/`, `agent-handoff/`, `docs/`):**
   - `docs/` does not exist in `c:\Users\finch\dev\DecisionForecast`. On Windows NTFS, `Articles/` and `articles/` resolve to the same directory.
   - `Articles/text/Драфт_отчета_v5.md` (`2026-11-13 23:28`, 217 lines) is the newest text, containing supervisor edits over `Драфт_отчета_v4.md` (`2026-11-12 20:34`): adding Giacomini–White (2006) conditional predictive ability test (`Драфт_отчета_v5.md:179`), Wilson (2019) Harmonic Mean $p$-value (HMP) across $h$ subsampled starting shifts (`line 168`), scoping $H_1$ strictly to `M3` vs `M1` (`lines 200–202`), and setting `T0 = M1` and `T2 = M3` (`line 215`).
   - `Articles/text/Диплом.md` (`2026-11-12 20:12`, 1102 lines) covers both Stage 1 and Stage 2 (`Mahalanobis SOCP`), matching `Articles/Tasks.md` (`2026-11-11`, 62 lines) on $Q=5$ quantiles (`Диплом.md:411,462`; `Tasks.md:59`) and $T_{\text{cal}}=60$ (`Диплом.md:417,673`; `Tasks.md:58`).
2. **R3 Reference Solutions Presence in `Articles/` (verified via recursive `Select-String` across `Articles/` and `agent-handoff/`):**
   - **Ref 1 (4-group orthogonal basis + `SPY`/`VIX` instead of `TreeSHAP`):** `Драфт_отчета_v5.md:60–61` omits `TreeSHAP` and uses endogenous `r_{t,k}` + Parkinson/GK + exogenous `RSI`, `MACD`, Bollinger width, `OBV` + news, **without** mentioning `SPY`/`VIX` or 4 orthogonal groups. `Диплом.md:445,617,835` and `Tasks.md:20` explicitly list `SPY` and `VIX`, while `Диплом.md:280–290,1034` still retain `TreeSHAP` despite `Архитектура_подачи_признаков_в_трансформеры.md:56–62` diagnosing GBDT–Transformer inductive bias mismatch.
   - **Ref 2 (`Time-MMD Late Fusion` + `FinBERT` 11th/`Scalar Mix` 9–12 + `768→16` `LayerNorm`/`Dropout 0.3–0.5`):** Zero matches for `Scalar Mix`, `11-й`, `12-го`, or `Wrapper` in `Articles/`. Both `Драфт_отчета_v5.md:22–24,91–103,214–215` and `Диплом.md:240–244,566–596` **reject Late Fusion (`Time-MMD`)** in favor of TimeXer Cross-Attention (`M3`) + 768D `FinBERT` + `Gated Attention MIL` (`T2`, Ilse et al. 2018) with a linear projection $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{d_{\text{text}}\times 768}$ (`v5:101–103`, no `LayerNorm`/`Dropout 0.3–0.5` specified). `Анализ_агрегации_новостей_и_дубликатов.md:34–73` and `Сводная_таблица_экспериментов.md:111–139` document the older implemented `15D` pipeline (3 FinBERT logits + polarity + entropy + 10D Spherical K-Means over 768D `FinLang`).
   - **Ref 3 (`ETO` $\to$ `LoRA` adapter over frozen quantile head / nonconformity score for differentiable portfolio layer):** Zero matches for `LoRA` in `Articles/`. `Теория_и_абляции_гладкой_конформной_оптимизации.md:14–35` explicitly rejects E2E KKT differentiation (`cvxpylayers`) at $N=61$ and prescribes pure ETO (`TimeXer-QR` $\to$ `CVaR-ACI` + `Exo-ACI` $\to$ closed-form Mahalanobis `SOCP`), while `Конформный_выбор_портфеля_анализ.md:56–72,172` and `Аналитический_отчет...pdf` §2–3, §5.5 discuss `cvxpylayers`/STE without `LoRA`.
3. **Experiment Tables Classification (`Articles/notes/03_experiments_and_audit/` & `agent-handoff/`):**
   - **Outdated MSE/MAE tables:** `Сводная_таблица_экспериментов.md` Section 1 rows `B1`–`P11.1` (`lines 14–51`), Section 1.3 (`lines 88–107`), Section 2 (`lines 111–139`), Section 3 (`lines 143–190`); `Анализ_SOTA_моделей_и_сравнение_с_DecisionForecast.md` (`lines 181–257`); `Архитектура_подачи_...md:13–19`; `Спецификация_TS_фичей_...md:821–843`; `agent-handoff/2026-09-*` through `2026-10-10_*`.
   - **Current Empirical QR/ACI tables (all executed with `c1_hierarchical_mlp_quantile`, $T=60, P=12, S=12$, $Q=3$ $\{0.10, 0.50, 0.90\}$, 30 TreeSHAP features, 15D KMeans text, 3 seeds):** `Сводная_таблица_экспериментов.md` rows `P12.1`–`P13.1` (`lines 52–56`), Section 1.1 (`lines 60–69`, matching `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:31–35`), Section 1.2 (`lines 72–84`, matching `agent-handoff/2026-10-14_1400_paper-economic-eval/report.md:40–84` heuristic Top-10 SNR backtest), and `agent-handoff/2026-10-12_*` reports.
   - **Synthetic/Template Placeholder tables (NOT real results):** `Протокол_оценки_и_абляции.md` Table in Section 3 (`lines 230–285`) and Table in Section 4 (`lines 351–400`).
4. **Internal Contradictions Observed:**
   - **Monotonicity Axis 3:** `Драфт_отчета_v5.md:75–77,216`, `Диплом.md:475–484,872`, and `Отчет_Финансы_...md:82–84` reject `Softplus Increments` and select **Chernozhukov Rearrangement (`N3`)**; `Протокол_оценки_и_абляции.md:329–334,353,408` selects **`Softplus-Increment Head` (`N3`)** over Chernozhukov (`N1`).
   - **Quantile grid & ES:** `Драфт_отчета_v5.md:45,56` uses $Q=15$ + trapezoidal ES; `Диплом.md:411,459,462` uses $Q=5$ + unweighted mean; `Диплом.md:1050` glossary says 3 quantiles.
   - **Calibration & Lookahead Bug:** `Драфт_отчета_v5.md:107–130` uses Asymmetric CQR/ACI ($M=250$, lagged $h$); `Диплом.md:672–690` uses Symmetric CQR ($T_{\text{cal}}=60$) + `Exo-ACI` ($\gamma_t = \gamma_0(1+\beta z_{\text{shock}})$) and writes $\text{err}_t = \mathbb{I}\{y_{t+h} \notin \mathcal{C}_{t+h}\}$ in $\hat{\alpha}_{t+1}$ (`line 684`, unlagged notation); `Теория_и_абляции...md:60,72,156` uses lagged `CVaR-ACI` + $\tilde{\alpha}_{t,k} = \alpha_{t,k} - \kappa \tanh(z_{\text{exo}})$.
   - **Portfolio `Port-0..5` & Smooth Conformal Portfolio:** `Диплом.md` Ch. 4–5 (`lines 755–888`) uses Ledoit–Wolf $\mathbf{C}_t$ on $T_{\text{cal}}=60$ ($N=61 > T_{\text{cal}}$), terminal $t+H$, no Leverage Dial, and `Port-0..5` starting with Buy&Hold/CPPS; `Теория_и_абляции...md` (`lines 76–140,196–203`) uses $K=5$ factor covariance on $M=250$, Trajectory Funnel $h=1\dots 7$, Leverage Dial $c_t^*$, and renumbers `Port-0..5` starting with Point PTO / Bonferroni Box CRO.

---

## 2. Logic Chain

1. Comparing file modification timestamps (`2026-11-13` for `Драфт_отчета_v5.md`, `2026-11-12` for `Диплом.md`, `2026-11-07` to `2026-11-11` for `notes/`) and diffing `v3 -> v4 -> v5` establishes that `Драфт_отчета_v5.md` reflects the most recent supervisor-approved Stage 1 QR protocol (`Q=15`, `Gated Attention MIL`, Asymmetric CQR/ACI, Panel DM + Giacomini–White + HMP + Holm–Bonferroni + MCS).
2. Cross-checking the 3 R3 Reference Solutions against all `.md` and `.pdf` files in `Articles/` shows they are **external benchmark targets introduced in `ORIGINAL_REQUEST.md`**, not documented in `Articles/` — in fact, `Articles/` actively argues against Late Fusion (`Time-MMD`) and E2E differentiable portfolio training (`cvxpylayers`) while omitting `SPY`/`VIX` in `v5` and omitting `FinBERT` layer-selection (`11th`/`Scalar Mix 9–12`), `LayerNorm/Dropout 0.3–0.5`, and `LoRA` everywhere.
3. Inspecting `Сводная_таблица_экспериментов.md`, `Протокол_оценки_и_абляции.md`, and `agent-handoff/` reports reveals that **all empirical runs executed so far** (`P12.1`–`P13.1`, economic eval) belong to an intermediate `c1_hierarchical_mlp_quantile` architecture ($T=60, Q=3$, TreeSHAP-30, 15D KMeans text, heuristic SNR portfolio), leaving the entire `Драфт_отчета_v5.md` (`Q=15`, `Gated MIL`, `M0–M3`, `T0–T2`, `N0–N3`, `D1/D2×C0–C2`, 6 baselines) and `Диплом.md` Stage 2 (`Port-0..5` Mahalanobis SOCP) **empirically unexecuted**.

---

## 3. Caveats

- This audit is **strictly static and scoped to `Articles/`, `agent-handoff/` reports, and root metadata**. Actual `src/`, `configs/`, `scripts/`, and `tests/` implementations are audited by Explorers 1 and 2; code-vs-theory validation in R3 requires combining this report with their code findings.
- `Articles/models/*.pdf` (the 40+ external academic reference PDFs) were listed (`306` files in listing) and verified via their notes/summaries in `Articles/notes/`, not read page-by-page individually; `Articles/notes/02_conformal_portfolio/Аналитический_отчет_...pdf` (6 pages) was read in full.
- Older archive files under `Articles/text/archive/` and `Articles/notes/archive/` were sampled by headings/lead sections and confirmed legacy per `Articles/notes/README.md`.

---

## 4. Conclusion

1. **Authoritative Theory Baseline:** Use `Articles/text/Драфт_отчета_v5.md` as ground truth for Stage 1 QR (`Q=15`, `TimeXer-QR`, `Gated Attention MIL`, Asymmetric CQR/ACI, full econometric test suite, 4-axis ablations), and `Диплом.md` + `Теория_и_абляции_гладкой_конформной_оптимизации.md` for Stage 2 Mahalanobis SOCP (resolving the `T_cal=60` vs `M=250`, Ledoit–Wolf vs low-rank factor, Leverage Dial, and `Port-0..5` numbering conflicts before implementation).
2. **R3 Reference Solution Gap:** Code auditors and subsequent implementers must treat the 3 R3 Reference Solutions in `ORIGINAL_REQUEST.md` (`4-group orthogonal basis + SPY/VIX`, `Time-MMD Late Fusion + FinBERT 11th/Scalar Mix 9–12 + 768→16 LayerNorm/Dropout`, and `LoRA adapter over frozen QR head / nonconformity score`) as **unwritten/divergent target specs relative to `Articles/`** — neither `Articles/` nor historical runs implement them.
3. **Table Hygiene:** Strictly exclude `Сводная_таблица_экспериментов.md` (`B1`–`P11.1`, §§1.3, 2, 3), `Анализ_SOTA_...md`, and `Протокол_оценки_и_абляции.md` synthetic Tables (§§3–4) from any current QR benchmark reporting.

---

## 5. Verification Method

1. Re-verify all file paths, line numbers, and verbatim formulas in `c:\Users\finch\dev\DecisionForecast\Articles\text\Драфт_отчета_v5.md` (`lines 1–217`), `Articles/text/Диплом.md` (`lines 1–1102`), `Articles/notes/02_conformal_portfolio/Теория_и_абляции_гладкой_конформной_оптимизации.md` (`lines 1–212`), `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md` (`lines 1–190`), and `Articles/notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md` (`lines 1–408`).
2. Re-run recursive search confirming absence of R3 keywords in `Articles/`:
   ```powershell
   Get-ChildItem -Path "Articles" -Recurse -Filter "*.md" | Select-String -Pattern "Scalar|LoRA|Wrapper|11-й|12-го"
   ```
3. Re-run diff between `Драфт_отчета_v4.md` and `Драфт_отчета_v5.md` via `uv run python` (`difflib.unified_diff`) to confirm supervisor edits.
4. **Invalidation conditions:** Any subsequent edit to `Articles/text/Драфт_отчета_v5.md` or `Диплом.md` after `2026-11-21`, or new experiment reports added to `agent-handoff/` / `03_experiments_and_audit/`.
