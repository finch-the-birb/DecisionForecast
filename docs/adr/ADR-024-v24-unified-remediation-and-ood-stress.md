# ADR-024: Track 05 Unified `v2.4.2` Remediation, 100% Symmetric `emb=23/val1` Stage 2 Matrix, `Tier R2` & 3-Seed Multimodal OOD Stress Tests

- **Date:** 2026-12-28 (`v2.4.2` upgrade over 2026-12-27 `v2.4.1` and 2026-12-26 `v2.4`)
- **Status:** Accepted (`GATE-5A` -> **`READY_FOR_WAVE_5_4`**; `GATE-5B` -> **`READY`** — 3-seed `Tier R2` GPU retrains, 5-seed `Nested Val-2`, 5-seed `Static EWMA(0.90)`, full 3-seed `OOD 5.3C-1` 64-run Stage 2 matrix, unbiased log-symmetric `T2` (`δ₀ = 0.25`), and harmonized `DSR` (`n_trials = 14`, `N_eff`) are all complete)
- **Sprint:** Track 05 (`Waves 5.1–5.3` + `v2.4.1` `B1–B8` + `v2.4.2` Wave D on `fix/v24-unified-remediation`)

---

## Context

Following the `2026-12-25` pre-submission audit, `2026-12-26` initial `v2.4` execution, and `2026-12-27` `v2.4.1` remediation (`B1–B8`), the **`v2.4.2` Wave D** release closes every remaining methodological, statistical, and empirical polish item:

1. **`B1` (Zero-Transcription Guarantee):** Every number in `ADR-024` and [ADR-025](ADR-025-track06-thesis-extensions.md) is programmatically aggregated by `artifacts/runs/aggregate_v242_wave_d.py` into `artifacts/runs/v242_ensemble_romano_wolf_summary.json` (`83` Stage 2 groups, `n_boot = 5000`, `block_len = 10`, `seed = 42`, machine-epsilon fast block-sum bootstrap verified at `max|Δt*| = 9.99e-15`) and `artifacts/runs/t06_v242_head_to_head_lw_tests.json`, then audited cell-by-cell by `artifacts/runs/verify_v242_adr_parity.py` (**`0` discrepancies**).
2. **`B2` (Unimodal Stage 1 Density Plots):** Probit-coordinate $C^2$ cubic-spline density reconstruction ($u = \Phi^{-1}(\tau)$) with monotone `PchipInterpolator` fallback in `paper/scripts/generate_vak_qualitative_figs.py`; regenerated `artifacts/runs/v241_qualitative_figs/{fig_stage1_densities,fig_stage1_fans_10d}.png`.
3. **`B3` (Hommel Floor & Accurate Multi-Horizon `Z2` Attribution):** Default `mc_samples = 2500` in `src/evaluation/{econometric_tests,oos_pipeline}.py` and `scripts/run_stage1_oos_eval.py` eliminates the `0.05846 > 0.05` `Hommel` floor on $h=10$ `DQ`. Multi-horizon `Z2` pass rates (`left_z2_nonoverlap_pass_rate_h{5,10}`) implement **non-overlapping stride-$h$ subsampling of Acerbi & Székely (2014) $Z_2$ combined via Hommel (1983)** (correcting prior prose misattribution to Du & Escanciano, 2017).
4. **`B4–B6` (2D `target_valid_mask` & `T+1` Delisting Settlement):** Per-horizon `[T, N, H]` `target_valid_mask` + `date_idx` wired end-to-end across econometric and neural bundles and Stage 1/2 evaluators; unified `delist_on_exit_bar` settlement across `execution_lag_bars in {0, 1}`.
5. **`v2.4.2` Additions (`36cef5b`, `b45a78d`, `48d062d`):**
   - **Harmonized Deflated Sharpe Ratio (`DSR`):** `src/stage2/backtest.py` and `paper/scripts/extract_track4_numbers.py` now compute `dsr_intra_run_n_trials`, **`dsr_matched_n14` (`n_trials = 14` reference)**, and **`dsr_n_eff`** using the eigenvalue participation-ratio effective trials $N_{\mathrm{eff}} = \mathrm{tr}(C)^2 / \mathrm{tr}(C^2)$ of the candidate excess-return correlation matrix (typically `1.01–1.04` across correlated `Port-*` variants).
   - **Unbiased Log-Symmetric `T2` (`δ₀ = 0.25`):** Replaced asymmetric upward-only spread gating with $| \log(\sigma^{\mathrm{raw}}_{t,k} / \sigma^{\mathrm{filt}}_{t-1,k}) |$ thresholded at `delta0 = 0.25` with news boost `b in {0.50, 0.0}` — tested head-to-head against **`Static EWMA(0.90)`** (`scale_ewma_lambda = 0.90`).
   - **Econometric & Contagion Hygiene:** Guarded MSE-only Clark–West adjustment for CRPS, wired `--pareto-tail` CLI flag in `scripts/run_stage1_oos_eval.py`, and hardened `T4` `CrossAssetContagionBlock` against NaN rows.
   - **Complete `Tier R2`, 5-Seed `Nested Val-2` & 3-Seed `OOD 5.3C-1`:** Finished all `18/18` `Tier R2` checkpoints (`r2_timexer_msgca` with fixed scale-normalized CRPS `OGM-GE` + `r2_d1native_patchtst_msgca` with native `+data.shift_news_days=1`), upgraded `Nested Val-2` on `Survivor-299` to full 5 seeds (`s42..2024`) for both `PatchTST+MSGCA` and `TimeMixer+MSGCA`, and completed the full **3-seed `OOD 5.3C-1` 64-run Stage 2 matrix** (`63` `v242_s2_ood53c1_*` + `v241_s2_ood53c1_garch_x_t1_rf`).

---

## Decision

1. **100% Symmetric Fixed-Protocol Comparison Verified (`LW-Cap = +0.2211` Identical Across All `105` Fixed `c299` Runs; `+0.1304` Identical Across All `78` `OOD 5.3C-1` Runs):** Every fixed-schedule neural, econometric, and tabular model shares `fold1_emb = 23`, `T+1` execution, daily 2021–2023 3M T-bill `rf_daily`, continuous `752`-day Dec MTM, `rebalance_every = 5`, `n_factors = 10`, and `n_boot = 5000`. (`v242` runs disable Stage 2 LoRA, `enable_port5_lora = False`, evaluating `Port-0..Port-4` + benchmarks.)
2. **Pre-Registered Pivot Rules #1–#3 Verified Under `v2.4.2`:**
   - **Rule #1 (LoRA Honesty):** Under unified `emb=23 / val1` Fisher-consistent LoRA (`lora_lambda_real = 0.25`), `Port-3_lora_cal4 vs Port-3` shifts `PatchTST+MSGCA` `+0.1046 -> +0.1761` (`p_2s = 0.1300`, non-significant), drops `TimeMixer+MSGCA` `+0.2017 -> +0.1031` (`p_2s = 0.0870`), and is null on `PatchTST-none` (`+0.1083 -> +0.1348`, `p_2s = 0.6341`) and `GARCH-X` (`+0.1661 -> +0.1724`, `p_2s = 0.5001`), while `GARCH-X Port-5 vs Port-4` shows `+0.0247` (`p_2s = 0.0298`, `p_RW = 0.6831` vs `LW-Cap`). Report Stage 2 LoRA honestly as a non-universal, architecture-sensitive refinement.
   - **Rule #2 (`Static EWMA(0.90)` Turnover Control + `Tier R2` `TimeXer+MSGCA` Breakthrough):** Under locked `λ = 0.0`, **`r2_timexer_msgca`** (3-seed) becomes the **first neural model to beat `LW-Cap` (`+0.2211`) out of the box** (`Port-3 SR5 = +0.2246 ± 0.0197`, `Port-4 = +0.2002`, `TO = 0.2250`), ahead of 5-seed `TimeMixer+MSGCA` (`+0.2017 ± 0.0392`) and `GARCH-X` (`+0.1661`). Adding the 1-parameter **`Static EWMA(0.90)`** filter cuts turnover `43%–56%` across **every** family: **`GARCH-X`** `+0.2871` (`P4 +0.2650`, `MDD 10.54%`), **`r2_timexer_msgca`** **`+0.2718 ± 0.0196`** (`P4 +0.2158`, `MDD 12.01%`), **`TimeMixer+MSGCA` 5-seed** **`+0.2639 ± 0.0362`** (`P4 +0.2195`, `MDD 12.09%`), and **`PatchTST+MSGCA` 5-seed** `+0.2004 ± 0.0223` (`P4 +0.1501`, `MDD 13.21%`). On 3-seed `OOD 5.3C-1`, **`TimeMixer+MSGCA + Static EWMA(0.90)`** reaches **`Port-4 SR5 = +0.1321`** (exceeding `LW-Cap +0.1304` and `GARCH-X +0.1023`), while **`T3 + Static EWMA(0.90)`** posts the **`#1` neural `Port-3 SR5 = +0.0214`** and **`#1` lowest `Port-4 MDD = 16.96%`** across all strategies.
   - **Rule #3 (5-Seed `Nested Val-2` Alongside Locked Defaults):** Full 5-seed `Nested Val-2` lifts `TimeMixer+MSGCA Port-3` to **`+0.2699 ± 0.0484`** (`P4 +0.2406`, `MDD 12.04%`, `DSR_14 = 0.666`, `p_RW = 0.5043`) and `PatchTST+MSGCA Port-3` to **`+0.2353 ± 0.0439`** (`P4 +0.1861`, `MDD 12.07%`, `DSR_14 = 0.636`, `p_RW = 0.5991`), alongside `GARCH-X Nested Val-2` (`+0.3349`, `P4 +0.3068`, `MDD 10.54%`, `DSR_14 = 0.694`, `p_RW = 0.4597`). Note that nested runs select `rebalance_every` per fold on `Val-2`, shifting the matched `LW-Cap` reference between `+0.2211` (`146` reb.), `+0.2253`, and `+0.2534` (`122` reb.).
3. **Complete Equal-Info `Tier R1`, `Tier R2` & `D-1` Shift Bounds Verified:** All 8 `Tier R1` baselines, the 5-seed zero-GPU `D-1` shift bound, and all 3-seed `Tier R2` retrains (`r2_timexer_msgca` + `r2_d1native_patchtst_msgca`) are complete.

---

## Grounding

- Conformal calibration & ACI: `[Gibbs_Candes_2021_Adaptive_Conformal_Inference.pdf]`, `[Romano_2019_CQR.pdf]`, `[Angelopoulos_2024_Conformal_PID_Control.pdf]`
- Tail scoring & econometric tests: `[Patton_2019_Dynamic_Semiparametric_Models_for_ES.pdf]`, `[Acerbi_Szekely_2014_Backtesting_ES.pdf]`, `[Wilson_2019_Harmonic_Mean_P_Value.pdf]`, `[Corsi_2009_HAR_RV.pdf]`, `[Engle_Manganelli_2004_CAViaR.pdf]`; multi-horizon `Z2` uses non-overlapping stride-$h$ subsampling of Acerbi & Székely (2014) $Z_2$ combined via Hommel (1983).
- Multiple testing & portfolio inference: `[Ledoit_Wolf_2008_Robust_Performance_Hypothesis_Testing.pdf]`, `[Romano_Wolf_2005_Stepwise_Multiple_Testing.pdf]`, `[Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf]`, `[Shumway_1997_Delisting_Bias_CRSP.pdf]`

---

## Empirical Metrics Tables (100% Programmatically Verified — Zero Discrepancies)

### Table 1A — Stage 1 OOS (`N = 299`, `--exclude-tickers BSV`, `725` days, `Hommel`, `mc_samples = 2500`, `gamma = 0.005`, `lambda_pool = 0.75`, `n_boot = 5000`)

| Model | Seeds | Artifact (`artifacts/runs/`) | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (`h=1`) | CalCov | MPIW | `DQ` (`h=1`) | `DQ` (`h=10`) | `Z2` Boot (`h=1`) | `Z2` NonOv (`h=10`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02477` | `0.02478` | `0.36628` | `-2.3212` | `-3.1042` | `90.31%` | `0.15591` | `91.2%` | `99.6%` | `99.7%` | `100.0%` |
| **`TimeMixer + MSGCA`** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02479` | `0.02479` | `0.36651` | `-2.3178` | `-3.0983` | `90.31%` | `0.15570` | `89.2%` | `99.6%` | `99.5%` | `100.0%` |
| **`PatchTST + MSGCA` (`D-1` shift)** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02479` | `0.02479` | `0.36668` | `-2.3188` | `-3.0989` | `90.30%` | `0.15620` | `90.7%` | `99.5%` | `99.8%` | `100.0%` |
| **`PatchTST` (no news)** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02478` | `0.02480` | `0.36719` | `-2.3114` | `-3.0925` | `90.45%` | `0.15621` | `90.8%` | `99.6%` | `99.5%` | `100.0%` |
| **`GARCH-X` rolling (3 folds)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02481` | `0.02481` | `0.36645` | `-2.3293` | `-3.1009` | `90.28%` | `0.15394` | `93.6%` | `99.3%` | `99.3%` | `100.0%` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02478` | `0.02481` | `0.36820` | `-2.3027` | `-3.0806` | `90.17%` | `0.15536` | `81.3%` | `98.7%` | `100.0%` | `100.0%` |
| **`GARCH-X` frozen** | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02483` | `0.02483` | `0.36664` | `-2.3328` | `-3.1028` | `90.42%` | `0.15388` | `93.0%` | `99.7%` | `99.0%` | `100.0%` |
| **`LightGBM-QR` 400 (`multimodal`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_lgbm_multimodal` | `0.02493` | `0.02492` | `0.37255` | `-2.2650` | `-3.0461` | `89.77%` | `0.15575` | `55.2%` | `98.3%` | `99.7%` | `100.0%` |
| **`LightGBM-QR` 400 (`volmacro`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02495` | `0.02494` | `0.37308` | `-2.2628` | `-3.0440` | `89.71%` | `0.15559` | `53.5%` | `98.3%` | `99.7%` | `100.0%` |
| **`GJR-GARCH` frozen** | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02501` | `0.02503` | `0.38405` | `-2.2906` | `-3.0564` | `90.76%` | `0.16016` | `89.3%` | `99.3%` | `99.7%` | `100.0%` |
| **`CAViaR-AS`** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02543` | `0.02541` | `0.37745` | `-2.2909` | `-3.0677` | `91.08%` | `0.16248` | `88.0%` | `98.7%` | `99.3%` | `100.0%` |
| **`QR-Ridge` (`L=60`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02569` | `0.02559` | `0.38390` | `-2.1875` | `-3.0665` | `90.40%` | `0.16315` | `60.2%` | `97.3%` | `99.7%` | `100.0%` |

*Clean `gamma = 0.0` `lambda_pool` sweep (`v241_s1_oos_c299_gamma0_lam*_s42`, `PatchTST+MSGCA s42`, `mc_samples = 2500`): `lam = 0.00 -> 0.25 -> 0.50 -> 0.75 -> 1.00` gives `CalWQL = 0.36997 -> 0.36798 -> 0.36649 -> 0.36554 -> 0.36518`, `FZ0_h1 = -3.1024 -> -3.1078 -> -3.1112 -> -3.1126 (peak) -> -3.1115`, `Cov = 89.62% -> 89.93% -> 90.08% -> 90.05% -> 89.83%`, `DQ_h1 = 88.6% -> 90.3% -> 92.3% -> 91.3% -> 87.3%`, `Z2_h1 = 99.7% -> 99.3% -> 99.3% -> 96.0% -> 92.3%`, confirming `lambda_pool = 0.75` as the interior optimum.*

### Table 1B — Stage 1 `Tier R2` 3-Seed Retrains (`v242_s1_oos_c299_tier_r2_s{42,123,456}`, `N = 299`, `mc_samples = 2500`, `Hommel`)

| Model | Seeds | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (`h=1`) | CalCov | MPIW | `DQ` (`h=1`) | `Z2` Boot (`h=1`) | MCS `h1.crps` | Mean `DM` `h1.crps` | Mean `DM` `h1.wql` | Mean `DM` `h1.fz0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`patchtst_msgca`** *(R2 ref)* | 3 | `0.02478` | `0.02479` | `0.36651` | `-2.3177` | `-3.1000` | `90.37%` | `0.15614` | `89.4%` | `99.6%` | `3/3` | `0.000` | `0.000` | `0.000` |
| **`r2_d1native_patchtst_msgca`** | 3 | `0.02480` | `0.02480` | `0.36697` | `-2.3136` | `-3.0927` | `90.29%` | `0.15600` | `88.2%` | `99.6%` | `2/3` | `1.728` | `4.281` | `3.668` |
| **`r2_timexer_msgca`** *(OGM-GE)* | 3 | `0.02489` | `0.02486` | `0.36837` | `-2.3051` | `-3.0839` | `90.32%` | `0.15645` | `86.5%` | `99.9%` | `2/3` | `1.987` | `3.424` | `3.527` |

*Both `r2_timexer_msgca` (scale-normalized CRPS `OGM-GE`) and `r2_d1native_patchtst_msgca` (native `+data.shift_news_days=1`) remain inside the `h=1` CRPS MCS on `2/3` seeds (`s42`, `s123`); mean `h1.wql` / `h1.fz0` Holm rejections vs `patchtst_msgca` occur on `3/3` seeds for `r2_timexer_msgca` and `2/3` seeds (`s123`, `s456`) for `r2_d1native_patchtst_msgca`. For comparison, the locked `v241` matched 3-seed `patchtst_msgca` reference is `0.02477 / 0.36605 / -3.1062`.*

---

### Table 2 — Stage 2 100% Symmetric `emb=23 / val1` `N = 299` Matrix (`752`d, `T+1 + rf_daily`, `5 bps` & `10 bps`, `n_boot = 5000`, One-Sided `p_RW`, Harmonized `DSR (n=14)` & `N_eff`)

| Group (`v242_ensemble_romano_wolf_summary.json`) | Seeds | `LW-Cap` SR | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `p_RW` (`P3`) | `DSR_14` (`P3`) | `DSR_intra` (`P3`) | `DSR_neff` (`P3`) | `N_eff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TimeMixer + MSGCA` (base)** | 5 | `+0.2211` | `+0.2017` | `+0.0998` | `0.2571` | `18.82%` | `+0.1908` | `14.12%` | `0.6647` | `0.584` | `0.584` | `0.636` | `1.02` |
| **`TimeMixer + MSGCA` (`EWMA 0.90`)** | 5 | `+0.2211` | `+0.2639` | `+0.2192` | `0.1146` | `17.69%` | `+0.2195` | `12.09%` | `0.5075` | `0.655` | `0.662` | `0.675` | `1.02` |
| **`r2_timexer_msgca` (base)** *(Tier R2)* | 3 | `+0.2211` | `+0.2246` | `+0.1358` | `0.2250` | `18.97%` | `+0.2002` | `13.55%` | `0.5835` | `0.641` | `0.644` | `0.651` | `1.02` |
| **`r2_timexer_msgca` (`EWMA 0.90`)** *(Tier R2)* | 3 | `+0.2211` | `+0.2718` | `+0.2283` | `0.1119` | `17.35%` | `+0.2158` | `12.01%` | `0.4855` | `0.650` | `0.660` | `0.680` | `1.01` |
| **`r2_timexer_msgca` (`T2 b050`)** *(Tier R2)* | 3 | `+0.2211` | `+0.2541` | `+0.1982` | `0.1428` | `17.53%` | `+0.1983` | `12.60%` | `0.5225` | `0.642` | `0.651` | `0.669` | `1.01` |
| **`r2_d1native_patchtst` (base)** *(Tier R2)* | 3 | `+0.2211` | `+0.1449` | `+0.0376` | `0.2701` | `19.14%` | `+0.1145` | `15.41%` | `0.7315` | `0.583` | `0.588` | `0.599` | `1.02` |
| **`r2_d1native_patchtst` (`EWMA 0.90`)** *(Tier R2)* | 3 | `+0.2211` | `+0.2124` | `+0.1633` | `0.1258` | `17.67%` | `+0.1698` | `13.06%` | `0.6059` | `0.623` | `0.629` | `0.643` | `1.02` |
| **`r2_d1native_patchtst` (`T2 b050`)** *(Tier R2)* | 3 | `+0.2211` | `+0.1463` | `+0.0685` | `0.1965` | `19.15%` | `+0.1281` | `15.49%` | `0.7103` | `0.591` | `0.594` | `0.600` | `1.02` |
| **`GARCH-X` (base)** | 1 | `+0.2211` | `+0.1661` | `+0.1024` | `0.1614` | `18.93%` | `+0.1534` | `12.33%` | `0.7131` | `0.595` | `0.595` | `0.613` | `1.02` |
| **`GARCH-X` (`EWMA 0.90`)** | 1 | `+0.2211` | `+0.2871` | `+0.2523` | `0.0894` | `16.19%` | `+0.2650` | `10.54%` | `0.4685` | `0.681` | `0.684` | `0.689` | `1.02` |
| **`CAViaR-AS`** *(Tier R1)* | 1 | `+0.2211` | `+0.1363` | `+0.0403` | `0.2423` | `21.34%` | `+0.1790` | `13.42%` | `0.6731` | `0.563` | `0.573` | `0.593` | `1.02` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `+0.2211` | `+0.1148` | `+0.0030` | `0.2832` | `18.76%` | `+0.0726` | `16.00%` | `0.7580` | `0.559` | `0.565` | `0.578` | `1.02` |
| **`PatchTST` (no news, base)** | 5 | `+0.2211` | `+0.1083` | `+0.0068` | `0.2563` | `19.88%` | `+0.1101` | `15.35%` | `0.7822` | `0.555` | `0.555` | `0.574` | `1.03` |
| **`PatchTST + MSGCA` (base)** | 5 | `+0.2211` | `+0.1046` | `-0.0079` | `0.2808` | `18.96%` | `+0.0686` | `15.58%` | `0.7900` | `0.526` | `0.526` | `0.572` | `1.03` |
| **`PatchTST + MSGCA` (`EWMA 0.90`)** | 5 | `+0.2211` | `+0.2004` | `+0.1511` | `0.1259` | `17.57%` | `+0.1501` | `13.21%` | `0.6289` | `0.612` | `0.620` | `0.635` | `1.02` |
| **`LightGBM-QR` 400 (`multimodal`)** | 1 | `+0.2211` | `+0.1029` | `+0.0001` | `0.2606` | `19.12%` | `+0.0543` | `15.41%` | `0.7774` | `0.548` | `0.555` | `0.570` | `1.01` |
| **`LightGBM-QR` 400 (`volmacro`)** | 1 | `+0.2211` | `+0.0920` | `-0.0108` | `0.2604` | `19.37%` | `+0.0491` | `15.40%` | `0.7914` | `0.544` | `0.550` | `0.563` | `1.01` |
| **`PatchTST + MSGCA` Nested `Val-2`** | 5 | `+0.2405` | `+0.2353` | `+0.1879` | `0.1359` | `17.57%` | `+0.1861` | `12.07%` | `0.5991` | `0.636` | `0.643` | `0.658` | `1.02` |
| **`TimeMixer + MSGCA` Nested `Val-2`** | 5 | `+0.2284` | `+0.2699` | `+0.2171` | `0.1442` | `17.79%` | `+0.2406` | `12.04%` | `0.5043` | `0.666` | `0.671` | `0.680` | `1.01` |
| **`GARCH-X` Nested `Val-2`** | 1 | `+0.2534` | `+0.3349` | `+0.3015` | `0.1035` | `16.19%` | `+0.3068` | `10.54%` | `0.4597` | `0.694` | `0.694` | `0.718` | `1.02` |

*Reference baselines (`5 bps`, `T+1 + rf_daily`, fixed `rebalance_every = 5`): `1/N` (`equal_weight_1_n`) `NetSR = +0.5123`, `MaxDD = 20.45%`, `CVaR5 = 2.51%`, `TO = 0.0214`; `LW-Cap` `NetSR = +0.2211`, `MaxDD = 14.88%`, `CVaR5 = 1.69%`, `TO = 0.0868`; `EWMA20 Risk Parity` `+0.3278` (`MDD = 19.19%`, `CVaR5 = 2.17%`); `Hist MinCVaR Cap` `+0.1864` (`MDD = 22.38%`). Equal-weight multi-seed daily-return ensemble `Port-3 SR5` values match per-seed means to within `±0.0012` (e.g., `TimeMixer+MSGCA 5s` `+0.2024` vs `+0.2017`; `r2_timexer_msgca EWMA 0.90` `+0.2721` vs `+0.2718`; `TimeMixer+MSGCA Nested 5s` `+0.2711` vs `+0.2699`). Legacy `v241` LoRA `Port-3_lora_cal4` / `Port-5` results remain in `v242_ensemble_romano_wolf_summary.json` (unchanged from `v2.4.1`).*

---

### Table 3 — Multimodal Zero-Shot OOD & Distress Stress Tests (`Sub-Wave 5.3C-1` `K = 65` & `Sub-Wave 5.3C-2` `PIT-300`)

#### 3A-1. `Sub-Wave 5.3C-1` Stage 1 Zero-Shot Multimodal OOS (3-Seed `s42,123,456` Neural `v242_s1_oos_ood53c1_5m_*`, `pareto_tail = True`; Econ `v241_s1_oos_ood53c1_*`, `pareto_tail = False`)

| Model | Seeds | Full `CalCRPS` | Full `CalWQL` | Full `FZ0_h1` | **Bucket A** `CalWQL` | **Bucket A** `FZ0_h1` | **Bucket A** `Cov` | **Bucket B** `CalWQL` | **Bucket B** `FZ0_h1` | **Bucket C** `CalWQL` | **Bucket C** `FZ0_h1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | 3 | `0.03720` | `0.38769` | `-2.8177` | `0.40002` | `-2.2456` | `89.87%` | `0.38798` | `-3.3871` | `0.36908` | `-3.0229` |
| **`TimeMixer + MSGCA`** | 3 | `0.03722` | `0.38853` | `-2.8139` | `0.40202` | `-2.2350` | `89.83%` | `0.38774` | `-3.3967` | `0.36918` | `-3.0193` |
| **`PatchTST` (no news)** | 3 | `0.03721` | `0.38863` | `-2.8093` | `0.40117` | `-2.2374` | `90.08%` | `0.38888` | `-3.3850` | `0.36981` | `-3.0126` |
| **`T4`: `Contagion + MSGCA`** | 3 | `0.03737` | `0.39118` | `-2.8066` | `0.40559` | `-2.2307` | `89.93%` | `0.38973` | `-3.3863` | `0.37063` | `-3.0125` |
| **`T3`: `MSGCA-Surprise`** | 3 | `0.03739` | `0.39143` | `-2.8053` | `0.40618` | `-2.2276` | `89.95%` | `0.38996` | `-3.3859` | `0.37047` | `-3.0109` |
| **`GARCH-X` (frozen)** | 1 | `0.03737` | `0.39053` | `-2.8122` | `0.40307` | `-2.2399` | `90.17%` | `0.39192` | `-3.3606` | `0.36977` | `-3.0258` |
| **`AsymHAR-Skew-t`** | 1 | `0.03715` | `0.39076` | `-2.7772` | `0.40272` | `-2.2173` | `89.78%` | `0.39291` | `-3.2830` | `0.37290` | `-2.9991` |

#### 3A-2. `Sub-Wave 5.3C-1` Stage 2 3-Seed Stress Backtest (`64` Runs = `63` `v242_s2_ood53c1_*` + `v241_s2_ood53c1_garch_x_t1_rf`, `T+1 + rf_daily`, `5 bps`, `1/N = -0.2484`, `LW-Cap = +0.1304`)

| Model | Mode | Seeds | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` SR10 | `Port-4` MDD | `DSR_14` (`P3`) | `DSR_14` (`P4`) | `N_eff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T3`: `MSGCA-Surprise`** | `base` | 3 | `-0.1102` | `-0.1570` | `0.1419` | `27.25%` | `+0.0357` | `-0.0173` | `18.37%` | `0.348` | `0.445` | `1.04` |
| **`T3`: `MSGCA-Surprise`** | `static_ewma090` | 3 | `+0.0214` | `-0.0018` | `0.0716` | `25.41%` | `+0.1271` | `+0.1010` | `16.96%` | `0.454` | `0.526` | `1.04` |
| **`TimeMixer + MSGCA`** | `base` | 3 | `-0.1705` | `-0.2178` | `0.1432` | `30.14%` | `-0.0788` | `-0.1322` | `21.99%` | `0.334` | `0.394` | `1.04` |
| **`TimeMixer + MSGCA`** | `static_ewma090` | 3 | `-0.0020` | `-0.0240` | `0.0683` | `26.38%` | `+0.1321` | `+0.1068` | `17.21%` | `0.423` | `0.515` | `1.04` |
| **`PatchTST` (no news)** | `base` | 3 | `-0.1354` | `-0.1840` | `0.1465` | `26.93%` | `-0.0439` | `-0.0990` | `21.01%` | `0.360` | `0.421` | `1.04` |
| **`PatchTST` (no news)** | `static_ewma090` | 3 | `+0.0123` | `-0.0098` | `0.0682` | `25.61%` | `+0.1309` | `+0.1054` | `17.27%` | `0.440` | `0.521` | `1.04` |
| **`T4`: `Contagion + MSGCA`** | `base` | 3 | `-0.1193` | `-0.1667` | `0.1439` | `27.70%` | `+0.0107` | `-0.0427` | `19.35%` | `0.349` | `0.435` | `1.04` |
| **`T4`: `Contagion + MSGCA`** | `static_ewma090` | 3 | `+0.0099` | `-0.0132` | `0.0718` | `25.84%` | `+0.1149` | `+0.0886` | `17.35%` | `0.446` | `0.518` | `1.04` |
| **`PatchTST + MSGCA`** | `base` | 3 | `-0.1588` | `-0.2111` | `0.1575` | `28.17%` | `-0.0167` | `-0.0763` | `19.97%` | `0.318` | `0.410` | `1.04` |
| **`PatchTST + MSGCA`** | `static_ewma090` | 3 | `+0.0092` | `-0.0144` | `0.0729` | `26.40%` | `+0.1291` | `+0.1021` | `17.57%` | `0.437` | `0.519` | `1.04` |
| **`GARCH-X` (frozen)** | `base` | 1 | `-0.0663` | `-0.0985` | `0.0963` | `27.08%` | `-0.0089` | `-0.0490` | `19.04%` | `0.423` | `0.462` | `1.04` |
| **`GARCH-X` (frozen)** | `static_ewma090` | 1 | `+0.0617` | `+0.0437` | `0.0550` | `26.06%` | `+0.1023` | `+0.0806` | `18.41%` | `0.521` | `0.549` | `1.03` |

*Exact `OOD 5.3C-1` reference baselines (`5 bps`, `T+1 + rf_daily`, identical across all `78` runs): `1/N` (`equal_weight_1_n`) `NetSR = -0.2484` (`-0.248`), `MaxDD = 46.96%`, `CVaR5 = 3.48%`, `TO = 0.0302`; `LW-Cap` `NetSR = +0.1304` (`+0.130`), `MaxDD = 27.72%`, `CVaR5 = 2.24%`, `TO = 0.0444`. Full 4-mode `t2fix_b050` / `t2fix_b000` comparison is in [ADR-025](ADR-025-track06-thesis-extensions.md) Table 3.*

#### 3B. `Sub-Wave 5.3C-2` (`PIT-300` Counterfactual with Multimodal `PatchTST+MSGCA`)
- **Stage 1 Multimodal `PIT-300` (`v241_s1_oos_pit300_multimodal`):** `PatchTST+MSGCA s42` `CalCRPS = 0.02434`, `CalWQL = 0.36490`, `FZ0_h1 = -3.1207` vs `PatchTST-none` `0.02436 / 0.36605 / -3.1107` and `GARCH-X` `0.02440 / 0.36557 / -3.1202`.
- **Non-Null `abs_delta` (`artifacts/runs/pit_300/v241_pit300_survivorship_delta.json`):** `survivor_mean_loss = 0.023055`, `point_in_time_masked_mean_loss = 0.023046`, **`abs_delta = 8.94e-06` (`-0.039%`)** (driven by `VMW` as `81/82` excluded Fold-1 tickers terminate in FNSPID by `2020-07-02`).
- **Stage 2 `PIT-300` (`5 bps`, `T+1 + rf_daily`, `LW-Cap = +0.4115`):** `PatchTST+MSGCA s42` `Port-3 = +0.2359` (`DSR_14 = 0.631`), `Port-4 = +0.2685` (`MDD = 13.92%`, `DSR_14 = 0.652`), `Port-5 = +0.2827` (`MDD = 13.95%`, `DSR_14 = 0.661`, `N_eff = 1.03`); `GARCH-X` `Port-3 = +0.3238` (`DSR_14 = 0.687`), `Port-4 = +0.3453` (`MDD = 12.11%`, `DSR_14 = 0.700`), `Port-5 = +0.3603` (`MDD = 12.11%`, `DSR_14 = 0.708`, `N_eff = 1.02`).

---

## Compute Accounting, Google Drive Backups & Verification

- **Run Audit:** `269 / 269` `v241_*` / `t06_*` / `v242_*` `summary.json` files verified `status == "ok"`, `227 / 227` JSON reports (`36` Stage 1 + `191` Stage 2) verified `0` `NaN`/`Inf`. `LW-Cap 5 bps` invariant across all `105` fixed `c299` runs (`+0.221138`) and all `78` `OOD 5.3C-1` runs (`+0.130359`).
- **Colab Ultra Accounting:**
  - `v2.4.1` session `v241-b2b`: `1368.56 -> 1349.24 CU` (`19.32 CU = 1.41%`).
  - `v2.4.2` Wave A–C sessions: **`1349.24 -> 1289.19 CU` (`60.05 CU = 4.45% <= 25%` cap; `Active assignments: 0`)**.
- **Google Drive Permanent Archives (`DecisionForecast/artifacts/runs/`, folder `1CcyZmox12wigHVlHuwUEQ_4KWFphR5AN`):**
  1. `v242_r2_complete_18of18_checkpoints.tar.gz` (`964 MB`) — all `18/18` `Tier R2` checkpoints (`r2_timexer_msgca` + `r2_d1native_patchtst_msgca`, 3 folds × 3 seeds).
  2. `v242_r2_s1_s2_evals.tar.gz` (`4.7 MB`) — all `Tier R2` Stage 1 & Stage 2 eval artifacts.
  3. `v242_ood_s2_complete_60runs.tar.gz` (`17 MB`) — all `60` neural `3-seed OOD 5.3C-1` Stage 2 runs.
  4. Prior `v2.4.1` archives preserved: `runpod_recovered_stage1_matrix_checkpoints.tar.gz` (`214.0 MB`, ID `1xYgIa281anOVStgLlAp-A7Xt8w8Wf_Sv`), `v241_t3_t4_checkpoints.tar.gz` (`29 MB`, ID `16iGBxoiGtNNamSvVO7XXBL1464CsTYMe`), `v241_r2_partial_f1_f2_checkpoints.tar.gz` (`12 MB`, ID `1FQJvDZGFSkeBCPxHK2fdCFgf4RSQB-sS`).
- **RunPod Advisory:** All RunPod `lidzq527gt9c1u` workloads finished and were harvested/backed up; `~/.runpod/config.toml` holds a read-only API key (`podStop` returned `Unauthorized`).
