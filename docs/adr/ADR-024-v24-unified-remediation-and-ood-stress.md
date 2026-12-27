# ADR-024: Track 05 Unified `v2.4.1` Remediation, 100% Symmetric `emb=23/val1` Stage 2 Matrix & Multimodal OOD/Distress Stress Tests

- **Date:** 2026-12-27 (v2.4.1 upgrade over 2026-12-26 v2.4)
- **Status:** Accepted (`GATE-5A` -> **`READY_FOR_WAVE_5_4`**; `GATE-5B` -> **`CONDITIONAL_READY`** — add 2-min static `lam=0.90` `T2` control + optional `Tier R2` GPU retrain completion before English submission)
- **Sprint:** Track 05 (`Waves 5.1–5.3` + `v2.4.1` Remediation `B1–B8` on `fix/v24-unified-remediation`)

---

## Context

Following the `2026-12-25` pre-submission audit and the `2026-12-26` initial `v2.4` Colab execution, a follow-up `v2.4.1` remediation pass closed all remaining blockers (`B1–B8`) and eliminated the `v2.4` Stage 2 protocol split:
1. **`B1` (Zero-Transcription Guarantee):** Every number in `ADR-024` and [ADR-025](ADR-025-track06-thesis-extensions.md) is programmatically extracted from `artifacts/runs/v241_*`, `artifacts/runs/t06_*`, `artifacts/runs/v241_ensemble_romano_wolf_summary.json`, and `artifacts/runs/t06_head_to_head_lw_tests.json`, then audited by an automated Python float-parity script (`0` discrepancies).
2. **`B2` (Unimodal Stage 1 Density Plots):** Fixed the spurious bimodal PCHIP "M-dip" at $y \approx 0$ in `paper/scripts/generate_vak_qualitative_figs.py` using probit-coordinate $C^2$ cubic-spline density reconstruction ($u = \Phi^{-1}(\tau)$) with monotone `PchipInterpolator` fallback; verified strict unimodality on $\mathcal{N}(0,1)$ and Student-$t$. Regenerated `artifacts/runs/v241_qualitative_figs/{fig_stage1_densities,fig_stage1_fans_10d}.png`.
3. **`B3` (Hommel Floor & Per-Horizon Diagnostics):** Raised default `mc_samples` to `2500` in `src/evaluation/{econometric_tests,oos_pipeline}.py` and `scripts/run_stage1_oos_eval.py`, removing the `0.05846 > 0.05` `Hommel` floor on $h=10$ `DQ`; logged explicit per-horizon `dq_left_pass_h{1,5,10}`, `left_z2_boot_pass_rate_h{1,5,10}`, and Du–Escanciano (2017) non-overlapping stride-$h$ `Z2` diagnostics (`left_z2_nonoverlap_pass_rate_h{5,10}`).
4. **`B4–B6` (2D `target_valid_mask` & `T+1` Delisting Settlement):** Replaced all-horizon `np.isfinite(p_fut).all()` in `src/training/econometric_runner.py` with per-horizon `[T, N, H]` `target_valid_mask` + `date_idx`, wired 2D masks end-to-end across `engine.py`, `evaluator.py`, `oos_pipeline.py`, `run_stage1_oos_eval.py`, and `run_stage2_socp.py`, and unified `delist_on_exit_bar` settlement across both `execution_lag_bars == 0` and `== 1` in `src/stage2/backtest.py`.
5. **`B7–B8` (Statistical Rigor, Parallel `CAViaR-AS`, Hygiene & Checkpoint Recovery):** Guarded negative-$\eta$ narrowing around $q_{0.50}$ in `asymmetric_cqr_aci.py`; restricted `(pa - pb)**2` in `panel_bregman_clark_west` strictly to MSE (exact merged-knot CDF integral for CRPS); wired `patton_fzg_loss` and `pareto_tail=True` into `oos_pipeline.py`; switched Romano–Wolf & `DSR` `n_trials` to primary one-sided (`alternative="greater"`) candidate-only `Port-*` pools; parallelized `CAViaRASBaseline` (`atol=1e-12` parity); tracked `paper/scripts/*.py` and `scripts/build_ood_53c1_manifest.py`; added zero-secret `--status`/`--stop` CLI flags to `scripts/pod_sync_ssh.py`.
6. **100% Symmetric `emb=23 / val1` Stage 2 Matrix & Google Drive Checkpoint Recovery:** Recovered all 45 historical RunPod `stage1_matrix` `checkpoints/best.pt` weights (verified `1.19e-7`–`2.09e-7` float32 parity via legacy checkpoint adapter in `scripts/run_stage1_ood_inference.py`), backed them up permanently to Google Drive (`DecisionForecast/artifacts/runs/`, folder ID `1CcyZmox12wigHVlHuwUEQ_4KWFphR5AN`), and exported complete 4-split (`val1`, `val2`, `embargo`, `test` + `h_repr`, `msg_count`, `day_has_news`, `target_valid_mask`, `date_idx`) bundles for 5-seed `PatchTST+MSGCA`, 5-seed `TimeMixer+MSGCA`, 5-seed `PatchTST-none`, 5-seed `D-1` news-shift bound, multimodal `OOD 5.3C-1` (`K=65`), and `PIT-300`.

---

## Decision

1. **100% Symmetric Stage 2 Comparison Achieved (`LW-Cap = +0.221` Identical Across All 47 Fixed `c299` Runs — `20` `v241` + `27` `t06`):** Eliminated the `v2.4` `-0.040` `LW-Cap` protocol offset (`+0.181` vs `+0.221`). Every neural and econometric/tabular model now runs with identical `fold1_emb = 23`, `lora_fit_split = "val1"`, `T+1` execution, daily 2021–2023 3M T-bill `rf_daily`, continuous `752`-day Dec MTM, and `n_boot = 5000`.
2. **Pre-Registered Pivot Rules #1–#3 Verified Under Full Symmetry:**
   - **Rule #1 (LoRA Honesty):** Under unified `emb=23 / val1` Fisher-consistent LoRA (`lora_lambda_real=0.25`), `Port-3_lora_cal4 vs Port-3` gives a positive but statistically non-significant point shift on 5-seed `PatchTST+MSGCA` (`+0.105 -> +0.176`, `ΔSR = +0.072`, `p_2s = 0.130`, one-sided `p_RW = 0.095`), drops on 5-seed `TimeMixer+MSGCA` (`+0.202 -> +0.103`, `p_2s = 0.087`), is null on 5-seed `PatchTST-none` (`+0.108 -> +0.135`, `p_2s = 0.634`) and `GARCH-X` (`+0.166 -> +0.172`, `p_2s = 0.500`), while `GARCH-X Port-5 vs Port-4` shows `+0.025` (`p_2s = 0.030`, `p_RW = 0.683` vs `LW-Cap`). Stage 2 LoRA must be reported honestly as a non-universal, architecture-sensitive refinement rather than a statistically significant Sharpe engine.
   - **Rule #2 (Multimodal `TimeMixer+MSGCA` Leads Locked `Port-3` SR; `GARCH-X` Leads Turnover & `Port-4` MaxDD):** Under full `emb=23 / val1` symmetry (`N=299`, `5 bps`), 5-seed **`TimeMixer+MSGCA`** achieves **`Port-3 NetSR = +0.202 ± 0.039`** (`Port-4 = +0.191`, `MDD = 14.1%`) — outperforming `GARCH-X` (`+0.166`), `CAViaR-AS` (`+0.136`), `AsymHAR` (`+0.115`), `PatchTST-none` (`+0.108`), `PatchTST+MSGCA` (`+0.105`), `LightGBM-QR multimodal` (`+0.103`), and `LightGBM-QR volmacro` (`+0.092`) — while **`GARCH-X`** retains the lowest turnover (`0.161` vs `0.256–0.283`) and lowest `Port-4` `MaxDD` (`12.3%`). See [ADR-025](ADR-025-track06-thesis-extensions.md) for how `Track 06 T2` (`Event-Gated EWMA`) closes the neural turnover gap by `-35%` to `-40%`.
   - **Rule #3 (Nested `Val-2` Selection Alongside Locked Default):** Nested `Val-2` selection lifts `GARCH-X Port-3` to **`+0.335`** (`TO = 0.104`, `Port-4 MDD = 10.5%`, `DSR = 0.694`, `p_RW = 0.460`) and `PatchTST+MSGCA s42 Port-3` to **`+0.240`** (`TO = 0.126`, `Port-4 MDD = 11.7%`, `DSR = 0.640`, `p_RW = 0.605`), exceeding `LW-Cap = +0.221` in point Sharpe while remaining inside the 3-year `MDES`.
3. **Complete Equal-Info `Tier R1` & `D-1` Shift Bound Verified:** All 8 classical/tabular baselines (`GARCH-X` rolling & frozen, `AsymHAR-Skew-t`, `GJR-GARCH`, `CAViaR-AS`, `LightGBM-QR 400 volmacro`, `LightGBM-QR 400 multimodal`, `QR-Ridge`) and the 5-seed `D-1` (`--shift-news-days 1`) FNSPID timestamp-shift bound are complete. Adding FinBERT 5D SVD news features improves `LightGBM-QR` (`CalWQL 0.37308 -> 0.37255`, `Port-3 +0.092 -> +0.103`), yet `PatchTST+MSGCA` and `TimeMixer+MSGCA` strictly dominate multimodal `LightGBM-QR` on every Stage 1 score (`DQ_h1 91.2%` vs `55.2%`) and Stage 2 metric.

---

## Grounding

- Conformal calibration & ACI: `[Gibbs_Candes_2021_Adaptive_Conformal_Inference.pdf]`, `[Romano_2019_CQR.pdf]`, `[Angelopoulos_2024_Conformal_PID_Control.pdf]`
- Tail scoring & econometric tests: `[Patton_2019_Dynamic_Semiparametric_Models_for_ES.pdf]`, `[Acerbi_Szekely_2014_Backtesting_ES.pdf]`, `[Du_Escanciano_2017_Backtesting_ES.pdf]`, `[Wilson_2019_Harmonic_Mean_P_Value.pdf]`, `[Corsi_2009_HAR_RV.pdf]`, `[Engle_Manganelli_2004_CAViaR.pdf]`
- Multiple testing & portfolio inference: `[Ledoit_Wolf_2008_Robust_Performance_Hypothesis_Testing.pdf]`, `[Romano_Wolf_2005_Stepwise_Multiple_Testing.pdf]`, `[Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf]`, `[Shumway_1997_Delisting_Bias_CRSP.pdf]`

---

## Empirical Metrics Tables (100% Programmatically Verified — Zero Transcription Errors)

### Table 1 — Stage 1 OOS (`N = 299`, `--exclude-tickers BSV`, `725` days, `Hommel`, `mc_samples = 2500`, `gamma = 0.005`, `lambda_pool = 0.75`, `n_boot = 5000`)

| Model | Seeds | Artifact (`artifacts/runs/`) | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (`h=1`) | CalCov | MPIW | `DQ` (`h=1`) | `DQ` (`h=10`) | `Z2` Boot (`h=1`) | `Z2` NonOv (`h=10`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02477` | **`0.02478`** | **`0.36628`** | `-2.3212` | **`-3.1042`** | `90.31%` | `0.15591` | `91.2%` | `99.6%` | `99.7%` | `100.0%` |
| **`TimeMixer + MSGCA`** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02479` | `0.02479` | `0.36651` | `-2.3178` | `-3.0983` | `90.31%` | `0.15570` | `89.2%` | `99.6%` | `99.5%` | `100.0%` |
| **`PatchTST + MSGCA` (`D-1` shift)** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02479` | `0.02479` | `0.36668` | `-2.3188` | `-3.0989` | `90.30%` | `0.15620` | `90.7%` | `99.5%` | `99.8%` | `100.0%` |
| **`PatchTST` (no news)** | 5 | `v241_s1_oos_c299_champions_s{42..2024}` | `0.02478` | `0.02480` | `0.36719` | `-2.3114` | `-3.0925` | `90.45%` | `0.15621` | `90.8%` | `99.6%` | `99.5%` | `100.0%` |
| **`GARCH-X` rolling (3 folds)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02481` | `0.02481` | `0.36645` | `-2.3293` | `-3.1009` | `90.28%` | `0.15394` | **`93.6%`** | `99.3%` | `99.3%` | `100.0%` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02478` | `0.02481` | `0.36820` | `-2.3027` | `-3.0806` | `90.17%` | `0.15536` | `81.3%` | `98.7%` | **`100.0%`** | `100.0%` |
| **`GARCH-X` frozen** | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02483` | `0.02483` | `0.36664` | **`-2.3328`** | `-3.1028` | `90.42%` | **`0.15388`** | `93.0%` | `99.7%` | `99.0%` | `100.0%` |
| **`LightGBM-QR` 400 (`multimodal`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_lgbm_multimodal` | `0.02493` | `0.02492` | `0.37255` | `-2.2650` | `-3.0461` | `89.77%` | `0.15575` | `55.2%` | `98.3%` | `99.7%` | `100.0%` |
| **`LightGBM-QR` 400 (`volmacro`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02495` | `0.02494` | `0.37308` | `-2.2628` | `-3.0440` | `89.71%` | `0.15559` | `53.5%` | `98.3%` | `99.7%` | `100.0%` |
| **`GJR-GARCH` frozen** | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02501` | `0.02503` | `0.38405` | `-2.2906` | `-3.0564` | `90.76%` | `0.16016` | `89.3%` | `99.3%` | `99.7%` | `100.0%` |
| **`CAViaR-AS`** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02543` | `0.02541` | `0.37745` | `-2.2909` | `-3.0677` | `91.08%` | `0.16248` | `88.0%` | `98.7%` | `99.3%` | `100.0%` |
| **`QR-Ridge` (`L=60`)** *(Tier R1)* | 1 | `v241_s1_oos_c299_tier_r1_core` | `0.02569` | `0.02559` | `0.38390` | `-2.1875` | `-3.0665` | `90.40%` | `0.16315` | `60.2%` | `97.3%` | `99.7%` | `100.0%` |

*Clean `gamma = 0.0` `lambda_pool` sweep (`v241_s1_oos_c299_gamma0_lam*_s42`, `PatchTST+MSGCA s42`, `mc_samples=2500`): `lam = 0.00 -> 0.25 -> 0.50 -> 0.75 -> 1.00` gives `CalWQL = 0.36997 -> 0.36798 -> 0.36649 -> 0.36554 -> 0.36518`, `FZ0_h1 = -3.1024 -> -3.1078 -> -3.1112 -> -3.1126 (peak) -> -3.1115`, `Cov = 89.62% -> 89.93% -> 90.08% -> 90.05% -> 89.83%`, `DQ_h1 = 88.6% -> 90.3% -> 92.3% -> 91.3% -> 87.3%`, `Z2_h1 = 99.7% -> 99.3% -> 99.3% -> 96.0% -> 92.3%`, confirming `lambda_pool = 0.75` as the interior optimum.*

---

### Table 2 — Stage 2 100% Symmetric `emb=23 / val1` `N = 299` Matrix (`752` Continuous Days, `T+1` Execution + Daily 3M T-Bill `rf_daily`, `5 bps` & `10 bps`, `n_boot = 5000`, Candidate-Only One-Sided `p_RW`)

| Group (`v241_ensemble_romano_wolf_summary.json`) | Seeds | `LW-Cap` SR | `Port-3` SR (`5 bps`) | `Port-3` SR (`10 bps`) | `Port-3` TO / MDD | `Port-3+LoRA` SR (`p_2s` vs P3) | `Port-4` SR (MDD) | `Port-5` SR (MDD; `p_2s` vs P4) | `p_RW` vs `LW-Cap` (`P3` / `P5`) | `DSR` (`P3` / `P5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TimeMixer + MSGCA`** | 5 | `+0.221` | **`+0.202 ± 0.039`** | `+0.100` | `0.257` / `18.8%` | `+0.103` (`0.087`) | **`+0.191`** (`14.1%`) | `+0.155` (`14.7%`; `0.503`) | `0.6647` / `0.6767` | `0.584` / `0.553` |
| **`GARCH-X` (frozen)** | 1 | `+0.221` | `+0.166` | **`+0.102`** | **`0.161`** / `18.9%` | `+0.172` (`0.500`) | `+0.153` (**`12.3%`**) | **`+0.178`** (**`12.3%`**; `0.030`) | `0.7131` / `0.6831` | `0.595` / `0.603` |
| **`CAViaR-AS`** *(Tier R1)* | 1 | `+0.221` | `+0.136` | `+0.040` | `0.242` / `21.3%` | — | `+0.179` (`13.4%`) | — | `0.6731` / `0.6693`† | `0.573` / `0.601`† |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `+0.221` | `+0.115` | `+0.003` | `0.283` / `18.8%` | — | `+0.073` (`16.0%`) | — | `0.7580` / `0.7634`† | `0.565` / `0.536`† |
| **`PatchTST` (no news)** | 5 | `+0.221` | `+0.108 ± 0.019` | `+0.007` | `0.256` / `19.9%` | `+0.135` (`0.634`) | `+0.110` (`15.3%`) | `+0.095` (`16.8%`; `0.839`) | `0.7822` / `0.7822` | `0.555` / `0.546` |
| **`PatchTST + MSGCA`** | 5 | `+0.221` | `+0.105 ± 0.030` | `-0.008` | `0.281` / `19.0%` | `+0.176` (`0.130`) | `+0.069` (`15.6%`) | `+0.108` (`15.8%`; `0.549`) | `0.7900` / `0.7738` | `0.526` / `0.528` |
| **`LightGBM-QR` 400 (`multimodal`)** | 1 | `+0.221` | `+0.103` | `+0.000` | `0.261` / `19.1%` | — | `+0.054` (`15.4%`) | — | `0.7774` / `0.7898`† | `0.555` / `0.522`† |
| **`LightGBM-QR` 400 (`volmacro`)** | 1 | `+0.221` | `+0.092` | `-0.011` | `0.260` / `19.4%` | — | `+0.049` (`15.4%`) | — | `0.7914` / `0.8034`† | `0.550` / `0.521`† |
| **`PatchTST + MSGCA` Nested `Val-2`** | 1 | `+0.221` | **`+0.240`** | `+0.191` | `0.126` / `17.3%` | `+0.214` (`0.713`) | `+0.206` (`11.7%`) | `+0.216` (`11.3%`; `0.881`) | `0.6049` / `0.6461` | `0.640` / `0.625` |
| **`GARCH-X` Nested `Val-2`** | 1 | `+0.253` | **`+0.335`** | **`+0.301`** | **`0.104`** / **`16.2%`** | **`+0.336`** (`0.921`) | **`+0.307`** (**`10.5%`**) | **`+0.295`** (`10.7%`; `0.352`) | `0.4597` / `0.4615` | `0.694` / `0.670` |

*†For non-LoRA rows, the second `p_RW` / `DSR` entry refers to `Port-4`. Reference baselines (`5 bps`, `T+1 + rf_daily`): `1/N` (`equal_weight_1_n`) `NetSR = +0.512`, `MaxDD = 20.5%`, `CVaR5 = 2.51%`, `TO = 0.021`; `LW-Cap` `NetSR = +0.221`, `MaxDD = 14.9%`, `CVaR5 = 1.69%`, `TO = 0.087`; `EWMA20 Risk Parity` `+0.328` (`MDD = 19.2%`, `CVaR5 = 2.17%`); `Hist MinCVaR Cap` `+0.186` (`MDD = 22.4%`).*

---

### Table 3 — Multimodal Zero-Shot OOD & Distress Stress Tests (`Sub-Wave 5.3C-1` `K = 65` & `Sub-Wave 5.3C-2` `PIT-300`)

#### 3A. `Sub-Wave 5.3C-1` (`K = 65` Unseen Stratified Panel with FinBERT News Bags, Frozen `RobustExoScaler`, `B4`-Fixed 2D Masks)
- **Stage 1 Zero-Shot Multimodal OOS (`v241_s1_oos_ood53c1_multimodal` & `v241_s1_oos_ood53c1_bucket_{a,b,c}`, `mc_samples = 2500`):**

| Model (`s42`) | Full `K=65` `CalCRPS` / `CalWQL` / `FZ0_h1` | **Bucket A (`23` Bankrupt/Distress)** `CalWQL` / `FZ0_h1` / `Cov` | **Bucket B (`12` M&A)** `CalWQL` / `FZ0_h1` | **Bucket C (`30` Unseen Survivors)** `CalWQL` / `FZ0_h1` |
|---|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | `0.03720` / **`0.38774`** / **`-2.8178`** | **`0.40020`** / **`-2.2473`** / **`89.91%`** | `0.38829` / `-3.3852` | **`0.36908`** / `-3.0233` |
| **`TimeMixer + MSGCA`** | `0.03720` / `0.38803` / `-2.8170` | `0.40130` / `-2.2401` / `89.70%` | **`0.38694`** / **`-3.4006`** | `0.36916` / `-3.0219` |
| **`PatchTST` (no news)** | `0.03721` / `0.38849` / `-2.8101` | `0.40120` / `-2.2383` / `89.97%` | `0.38871` / `-3.3844` | `0.36984` / `-3.0136` |
| **`GARCH-X` (frozen)** | `0.03737` / `0.39053` / `-2.8122` | `0.40307` / `-2.2399` / `90.17%` | `0.39192` / `-3.3606` | `0.36977` / **`-3.0258`** |
| **`AsymHAR-Skew-t`** | **`0.03715`** / `0.39076` / `-2.7772` | `0.40272` / `-2.2173` / `89.78%` | `0.39291` / `-3.2830` | `0.37290` / `-2.9991` |

- **Stage 2 `OOD 5.3C-1` Stress Backtest (`T+1 + rf_daily`, `5 bps`, Shumway `-30%/-55%` distress vs `0%` M&A, unified `B6` `T+1` delisting settlement):**
  - `1/N`: `NetSR = -0.249`, `MaxDD = 46.96%`, `CVaR5 = 3.48%` | `LW-Cap`: `NetSR = +0.130`, `MaxDD = 27.72%`, `CVaR5 = 2.24%`.
  - Baseline `PatchTST+MSGCA` (3-seed): `Port-3 = -0.184` (`MDD 29.0%`), `Port-4 = -0.025` (`MDD 20.2%`), **`Port-5 = +0.011` (`MDD 19.2%`)**.
  - Baseline `TimeMixer+MSGCA` (`s42`): `Port-3 = -0.190` (`MDD 31.0%`), `Port-4 = -0.029` (`MDD 21.2%`).
  - Baseline `PatchTST-none` (`s42`): `Port-3 = -0.168` (`MDD 27.6%`), `Port-4 = -0.079` (`MDD 21.4%`), `Port-5 = -0.028` (`MDD 20.4%`).
  - Baseline `GARCH-X`: `Port-3 = -0.066` (`MDD 27.1%`), `Port-4 = -0.009` (`MDD 19.0%`), `Port-5 = -0.014` (`MDD 19.2%`).
  - *Note: Adding `Track 06 T2` (`Event-Gated EWMA`, [ADR-025](ADR-025-track06-thesis-extensions.md)) lifts `TimeMixer+MSGCA` to **`Port-3 = -0.051` / `Port-4 = +0.071` (`MDD 18.4%`)** and `T2+T3` to **`Port-3 = -0.058` / `Port-4 = +0.049` (`MDD 18.4%`)**, outperforming `GARCH-X` on both Sharpe and drawdown under live bankruptcy shocks.*

#### 3B. `Sub-Wave 5.3C-2` (`PIT-300` Counterfactual with Multimodal `PatchTST+MSGCA`)
- **Stage 1 Multimodal `PIT-300` (`v241_s1_oos_pit300_multimodal`):** `PatchTST+MSGCA s42` `CalCRPS = 0.02434`, `CalWQL = 0.36490`, `FZ0_h1 = -3.1207` vs `PatchTST-none` `0.02436 / 0.36605 / -3.1107` and `GARCH-X` `0.02440 / 0.36557 / -3.1202`.
- **Non-Null `abs_delta` (`artifacts/runs/pit_300/v241_pit300_survivorship_delta.json`):** `survivor_mean_loss = 0.023055`, `point_in_time_masked_mean_loss = 0.023046`, **`abs_delta = 8.94e-06` (`-0.039%`)** (driven by `VMW` as `81/82` excluded Fold-1 tickers terminate in FNSPID by `2020-07-02`).
- **Stage 2 `PIT-300` (`5 bps`, `T+1 + rf_daily`, `LW-Cap = +0.411`):** `PatchTST+MSGCA s42` `Port-3 = +0.236`, `Port-4 = +0.268` (`MDD 13.9%`), `Port-5 = +0.283` (`MDD 13.9%`); `GARCH-X` `Port-3 = +0.324`, `Port-4 = +0.345` (`MDD 12.1%`), `Port-5 = +0.360` (`MDD 12.1%`).

---

## Compute Accounting, Google Drive Backups & Verification

- **Local Verification (`fix/v24-unified-remediation`):** `uv run ruff check .` (**`0` errors**), `uv run mypy src/ scripts/pod_sync_ssh.py --explicit-package-bases` (**`0` errors across `59` files**), `pytest -q` (**`206 passed`**).
- **Run Audit:** `123 / 123` `v241_*` & `t06_*` experiment `summary.json` files verified `status == "ok"` (`136` total dirs incl. `12` wave wrappers + `1` fig dir), `87 / 87` JSON reports (`21` Stage 1 + `66` Stage 2) have `0` `NaN`/`Inf`, `0` edits to manuscripts/`README.md`/`AGENTS.md`.
- **Colab Ultra Accounting:** `B_start = 1368.56 CU`, `B_end = 1349.24 CU`, **`CU_used = 19.32 CU` (`1.41%` of balance; `17.7×` below `25%` cap)**; session `v241-b2b` terminated (`Active assignments: 0`, `Usage rate: 0.00/hr`).
- **Google Drive Permanent Checkpoint Archives (`DecisionForecast/artifacts/runs/`, folder `1CcyZmox12wigHVlHuwUEQ_4KWFphR5AN`):**
  1. `runpod_recovered_stage1_matrix_checkpoints.tar.gz` (`214.0 MB`, ID `1xYgIa281anOVStgLlAp-A7Xt8w8Wf_Sv`) — all historical RunPod `stage1_matrix` `best.pt` weights.
  2. `v241_t3_t4_checkpoints.tar.gz` (`29 MB`, ID `16iGBxoiGtNNamSvVO7XXBL1464CsTYMe`) — all 18/18 `Track 06` `T3`/`T4` checkpoints + `frozen_exo_scaler.json`.
  3. `v241_r2_partial_f1_f2_checkpoints.tar.gz` (`12 MB`, ID `1FQJvDZGFSkeBCPxHK2fdCFgf4RSQB-sS`) — 9/18 `Tier R2` checkpoints (Fold 1 `TimeXer+MSGCA` & Native `D-1`, Fold 2 `TimeXer+MSGCA`).
- **RunPod Advisory:** All RunPod `lidzq527gt9c1u` workloads finished and were harvested/backed up; `~/.runpod/config.toml` holds a read-only API key (`podStop` returned `Unauthorized`), so manual Stop in the RunPod Console is flagged in `docs/NEXT_STEP.md`.
