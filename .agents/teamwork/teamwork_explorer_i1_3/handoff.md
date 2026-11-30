# Handoff Report — Iteration-1 Explorer 3 (Theory Conclusions, Audit Tables & R4 Transfer Package)

**Core Summary:** Static verification of `Articles/text/Драфт_отчета_v5.md` (lines 1–217), theoretical notes in `Articles/notes/01..02`, audit tables in `Articles/notes/03_experiments_and_audit/`, and the Oct 13–14 experiment reports (`agent-handoff/2026-10-14_*`) confirms that `Драфт_отчета_v5.md` is largely consistent with modern conformal/QR theory (barring two small-sample/quadrature caveats), whereas `Протокол_оценки_и_абляции.md`, `Диплом.md`, `Инсайты_текстовой_ветки_Gated_MIL.md`, `Сводная_таблица_экспериментов.md`, and the Oct 13–14 runner reports contain major theoretical contradictions, lookahead leaks, and invalidated claims. Exact MSE-vs-QR line ranges and a verified 7-file R4 transfer package + P0/P1/P2 rewrite plan are delivered in `analysis.md`.

---

## 1. Observation

All files below were directly inspected via `read_file` and read-only `Get-ChildItem`/`git log`:

1. **`Articles/text/Драфт_отчета_v5.md` (`lines 1-217`):**
   - `lines 43-45, 143-145`: Defines $Q=15$ left-tail-dense grid $\mathcal{T} = \{0.005, 0.01, 0.015, 0.025, 0.035, 0.05, 0.075, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99\}$ and $\text{CRPS} \approx \frac{2}{Q}\sum_{m=1}^Q \rho_{\tau_m}(y_{t+h} - \hat{q}_{t+h}^{(\tau_m)})$.
   - `lines 50-56, 127-129, 151-153`: Positive $\widehat{\text{ES}}_{\alpha/2}$ trapezoidal quadrature (`line 56`), $\widehat{\text{ES}}^{\text{cal}} = \widehat{\text{ES}}^{\text{raw}} + \hat{\eta}^{\text{left}}$ (`line 129`), Patton $\mathcal{L}_{\text{FZ0}}$ with $(v_t, e_t) = (\hat{q}^{(\alpha/2)}, -\widehat{\text{ES}})$ (`lines 151-153`).
   - `lines 75-77, 216`: Rejects Softplus increments (`N1`) due to $\tau_1=0.005$ noise anchoring; adopts Chernozhukov rearrangement (`N3`) + $\lambda_{\text{cross}}$.
   - `lines 87-97`: RevIN on daily log-returns $r_{\tau,k}$ with $h\mu_{t,k} + \sqrt{h}\sigma_{t,k}\tilde{q}$ denormalization.
   - `lines 99-103`: `Gated Attention MIL` with $\mathbf{s}_{t,k}=\mathbf{0}$ on zero-news days.
   - `lines 111-125`: Asymmetric CQR+ACI on lagged window $\mathcal{I}_{\text{cal}}^{(t,h)} = \{t-h-M+1,\dots,t-h\}$ ($M=250$), verified at $t$ for forecast made at $t-h$.
   - `lines 155-179`: Per-ticker tail tests ($\text{LR}_{\text{uc}}, \text{LR}_{\text{cc}}, \text{DQ}_{\text{OOS}}, Z_2$) with stride-$h$ subsampling + Wilson HMP (`line 168`) and Newey-West HAC / DM / Giacomini-White / Holm / MCS (`lines 169-181`).

2. **Theoretical Notes Contradictions:**
   - `Articles/notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md:329-333, 353, 359, 408`: Labels `Softplus-Increment Head` as `N3` (winning reference `QL=0.00812, Winkler=0.0472`) over `Chernozhukov` `N1` (`QL=0.00825, Winkler=0.0485`).
   - `Articles/text/Диплом.md:684`: $\hat{\alpha}_{t+1} = \hat{\alpha}_t + \gamma_t(\alpha - \text{err}_t)$ with $\text{err}_t = \mathbb{I}\{y_{t+h} \notin \mathcal{C}_{t+h}\}$.
   - `Articles/text/Диплом.md:686-688`: $\gamma_t = \gamma_0(1 + \beta \cdot z_{\text{shock}, t})$.
   - `Articles/text/Диплом.md:760-773`: Ledoit-Wolf $\mathbf{C}_t$ and Mahalanobis quantile $r_{1-\alpha}$ for $N=61$ estimated on $T_{\text{cal}}=60$ ($\tau \in [t-T_{\text{cal}}, t]$) with symmetric $s_{i,t} = \frac{1}{2}(\hat{q}^{(0.95)} - \hat{q}^{(0.05)})$.
   - `Articles/notes/02_conformal_portfolio/Теория_и_абляции_гладкой_конформной_оптимизации.md:58-68, 80-86, 154-158`: Requires $h$-lagged $\text{err}_{t-h+1}$ (Theorem 1), $M=250$ low-rank factor covariance ($K=5$ + $\Psi_t$), and level modulation $\tilde{\alpha}_{t,k} = \text{clip}(\alpha_{t,k} - \kappa \tanh(z_{\text{exo},t,k}))$.
   - `Articles/notes/02_conformal_portfolio/Аналитический_отчет_Проблематика_и_перспективы_гладкой_конформной_оптимизации_портфеля.pdf` §5.2 (page 4): Replaces symmetric spread with asymmetric downside semi-spread $\hat{\sigma}_{a,t}^{(-)} = \hat{q}_{a,t}^{0.50} - \hat{q}_{a,t}^{0.10}$.
   - `Articles/notes/01_forecasting_and_risk/Инсайты_текстовой_ветки_Gated_MIL.md:52`: *"в канал подается обучаемый токен отсутствия новостей $\mathbf{c}_{\emptyset} = \mathbf{0}$"*.

3. **Experiment Reports & Code Reality:**
   - `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:19-23, 31-35, 51-57` & `Сводная_таблица_экспериментов.md:56, 66-68`: Claim ACI `79.91% ± 0.21%` confirms Gibbs & Candès (2021) and beats GARCH(1,1) across all 3 folds (`2021 H2`, `2022 H2`, `2023 H2`).
   - Actual `src/evaluation/conformal.py:74, 81-106`: Uses `norm.ppf(1 - alpha_t/2) / norm.ppf(1 - alpha/2)`, single `[H]` `alpha_t` vector across all 61 stacked tickers, unlagged `targets_tensor[t, :]`, and two-sided miss indicator.
   - Actual `src/evaluation/garch_baseline.py:57`: Uses `arch_model(..., vol="Garch", p=1, q=1, dist="normal")`.
   - `agent-handoff/2026-10-14_1400_paper-economic-eval/report.md:15-24, 37-84, 90-116` & `Сводная_таблица_экспериментов.md:72-84`: Claim ACI SNR proves economic alpha (`+25.58%` CAGR, Sharpe `1.31` on Fold 2), while `report.md:83` shows Fold 3 Long-Short ACI SNR = **`-17.55 ± 28.00%` CAGR, Net Sharpe `-1.68 ± 2.20`, MaxDD `25.51 ± 12.85%`**, Fold 1 Long-Short = `-8.46%` CAGR (`Sharpe -0.54`), and Fold 2 Long-Only = `-10.56%` CAGR (`Sharpe -0.28`).
   - Actual `scripts/paper_economic_eval.py:396-403, 440-446`: Computes `step_days = d_next_idx - d_curr_idx` on union calendar `sorted_dates` and indexes per-ticker `prices[end_idx - 1 + step_days]`; `lines 219-239` implement equal-weight `Top-10` SNR heuristic; `src/data/walk_forward.py:55, 59, 63` sets full-year test splits (`2021-01-01..2021-12-31`, etc.), not `H2`.
   - Exact line ranges of MSE vs QR tables verified across `Сводная_таблица_экспериментов.md` (`lines 9-51, 88-190` MSE vs `lines 52-56, 60-84` QR), `Протокол_оценки_и_абляции.md` (`lines 230-285, 351-400` synthetic), and `Анализ_SOTA_...md` (`lines 181-225, 257` MSE).

4. **Verified R4 Package Files (7 files):**
   1. `Articles/text/Драфт_отчета_v5.md`
   2. `configs/model/c1_hierarchical_mlp_quantile.yaml`
   3. `src/models/timexer_hierarchical.py`
   4. `src/models/heads.py`
   5. `src/data/text_compact.py`
   6. `src/evaluation/conformal.py`
   7. `scripts/paper_economic_eval.py`

---

## 2. Logic Chain

1. Because `conformal.py:74, 81-106` uses Gaussian `norm.ppf` ratio scaling, leaks `alpha_t` sequentially across 61 tickers, and updates `alpha_{t+1}` using unrealized `targets_tensor[t, :]` on $H=7$, the `79.91% ± 0.21%` pooled coverage in `walkforward report.md` is an artifact of lookahead + cross-ticker averaging rather than valid lagged CQR+ACI, invalidating the report's conclusion that Gibbs & Candès (2021) guarantees were empirically verified.
2. Because `garch_baseline.py:57` runs normal-innovation `GARCH(1,1)` rather than `GJR-GARCH Skew-t`, beating it does not validate superiority over the `v5` asymmetric heavy-tailed econometric baseline.
3. Because `paper_economic_eval.py:440-446` applies union-calendar `step_days` to per-ticker price indices, uses unhedged `Top-K` SNR selection (which triggers Selection Bias), mislabels full-year walk-forward splits as `H2`, and its own Fold 3 Long-Short ACI SNR loses `-17.55%` CAGR (`Sharpe -1.68`), the conclusion in `paper-economic-eval/report.md:115-116` is invalidated by both a calendar bug and post-hoc regime cherry-picking.
4. Because `Протокол_оценки_и_абляции.md` (`N3=Softplus`) directly contradicts `Драфт_отчета_v5.md` (`N3=Chernozhukov`) and uses synthetic numbers, and `Диплом.md` (`lines 684, 686-688, 760-773`) contains unlagged `err_t`, reactive `gamma_t`, and singular $N=61 > T_{\text{cal}}=60$ Ledoit-Wolf covariance, `Драфт_отчета_v5.md` (Stage 1) and `Теория_и_абляции_...md` + `Аналитический_отчет_...pdf` (Stage 2) must be treated as the sole theoretical ground truth—with `v5` needing fixes only for unweighted $2/Q$ CRPS quadrature (`line 145`) and small-sample $T/h \approx 36$ HMP test breakdown (`line 168`).
5. Separating `Сводная_таблица_экспериментов.md` at `lines 51/52` (`B1–P11.1` + `§§1.3, 2, 3` = legacy MSE; `P12.1–P13.1` + `§§1.1–1.2` = executed `Q=3, T=60` QR) prevents mixing obsolete MSE benchmarks or synthetic templates (`Протокол_оценки_и_абляции.md:230-285, 351-400`) into final thesis claims.

---

## 3. Caveats

- Strictly static audit: no code, training, or data pipelines were executed, so the exact quantitative impact of the `step_days` union-calendar bug in `paper_economic_eval.py:440-446` on the reported Fold 1–3 Sharpe/CAGR numbers (which depend on exact missing-bar dates per ticker) is identified structurally rather than re-computed dynamically.
- Saved MLflow / `outputs/2026-10-13/*` run directories referenced in `walkforward report.md:89-97` were not inspected as binary `.pt` checkpoints; claims are anchored to the tracked Markdown reports, `src/`, `scripts/`, and `configs/`.
- In the R4 transfer list, choosing 7 files out of ~11 key files necessarily excludes `src/models/timexer_hierarchical_mlp.py`, `src/models/losses.py`, `src/data/walk_forward.py`, and `src/training/train.py` from the attachment cap; all 4 are explicitly cross-referenced in `analysis.md §3.1–3.2`.

---

## 4. Conclusion

1. **Authoritative Theory Baseline:** Use `Articles/text/Драфт_отчета_v5.md` for Stage 1 (fixing CRPS trapezoidal weights at `line 145` and clarifying small-sample $T/h$ limits at `line 168`) and `Теория_и_абляции_гладкой_конформной_оптимизации.md` + `Аналитический_отчет_...pdf §5.2` for Stage 2. Explicitly repudiate the Softplus conclusion in `Протокол_оценки_и_абляции.md`, the lookahead/singular-covariance formulas in `Диплом.md:684, 688, 760-773`, and the contradictory `c_empty = 0` wording in `Инсайты_текстовой_ветки_Gated_MIL.md:52`.
2. **Invalidated Experiment Conclusions:** Do **not** present the Oct 13–14 ACI coverage (`79.91%`) or `paper_economic_eval.py` (`+25.58%` CAGR) numbers as valid confirmation of theory until P0 fixes (`conformal.py`, `paper_economic_eval.py`, `train.py`, `fnspid_dual_ts.yaml`, `text_series.py`) and P1 baselines (`Q=15`, `L=96`, `GJR-GARCH Skew-t`, `PatchTST-QR`, `iTransformer-QR`, `DLinear-QR`, `QR-Ridge`, `CAViaR-AS`, `Gated MIL`, Kupiec/Christoffersen/DQ/$Z_2$) are implemented and re-run.
3. **Table Hygiene & R4 Package:** Isolate `Сводная_таблица_экспериментов.md` lines `52-56, 60-84` as executed `Q=3, T=60` QR runs (with caveats), mark lines `9-51, 88-190` + `Анализ_SOTA_...md:181-225` as legacy MSE and `Протокол_оценки_и_абляции.md:230-285, 351-400` as synthetic templates, and attach the verified **7-file** R4 package listed in `analysis.md §3.1`.

---

## 5. Verification Method

Independent verification without executing training:
1. Inspect `Articles/text/Драфт_отчета_v5.md` lines `45, 56, 75-77, 111-129, 145, 151-168, 216`.
2. Inspect `Articles/notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md` lines `230-285, 329-400, 408` and `Сводная_таблица_экспериментов.md` lines `9-190`.
3. Inspect `Articles/text/Диплом.md` lines `684-688, 760-773` and `Инсайты_текстовой_ветки_Gated_MIL.md` line `52`.
4. Inspect `src/evaluation/conformal.py` lines `74-106`, `src/evaluation/garch_baseline.py` line `57`, `scripts/paper_economic_eval.py` lines `219-239, 396-446`, and `src/data/walk_forward.py` lines `52-65`.
5. Verify existence of all 7 R4 files via:
   `Test-Path Articles/text/Драфт_отчета_v5.md, configs/model/c1_hierarchical_mlp_quantile.yaml, src/models/timexer_hierarchical.py, src/models/heads.py, src/data/text_compact.py, src/evaluation/conformal.py, scripts/paper_economic_eval.py`
6. **Invalidation conditions:** Any subsequent commit on `feat/phase2-timexer` modifying `conformal.py`, `paper_economic_eval.py`, `garch_baseline.py`, `train.py`, or `Драфт_отчета_v5.md` requires re-auditing the affected lines.
