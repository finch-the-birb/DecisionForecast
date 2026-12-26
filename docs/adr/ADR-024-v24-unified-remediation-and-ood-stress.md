# ADR-024: Track 05 Unified `v2.4` Remediation, Symmetric Stage 2 Matrix & Zero-Retrain OOD/Distress Stress Tests

- **Date:** 2026-12-26
- **Status:** Accepted (`GATE-5A` -> **`READY_FOR_WAVE_5_4`** conditional on mandatory disclosures; `GATE-5B` -> **`TUNE_OR_FIX`**)
- **Sprint:** Track 05 (`Waves 5.1–5.3` on `fix/v24-unified-remediation` @ `e0391e0`, branched from `feat/stage2-lora-all-cals` @ `c0439af`)

---

## Context

Following the `2026-12-25` 2-round adversarial `/swarm` + `/audit-state` + `/venue-review` pre-submission audit (`Verdict: TUNE_OR_FIX`, `Tier R3 Full Neural GPU Retrain = NOT NEEDED`), Track 05 (`docs/plans/05_UNIFIED_V24_REMEDIATION_PLAN.md`) mandated a unified `v2.4` remediation spanning:
1. **Wave 5.1 (Stage 1 Hardening):** Fixing post-hoc CQR/ACI bugs (interior quantile compression before `np.sort`, calendar `[Val-2, Test]` maturity recovering 9 scores at `Test[0]`, dynamic per-ticker `a_left[k]/a_right[k]` pooled ACI, `tail_mode` guard parity), econometric test & scoring fixes (`wilson_hmp` `L==1` + Nolan `S_1` `+ln(pi/2)` + `hommel` default, `DQ` zero-hit/rank fallback to exact Kupiec, full negative-cone `FZ0` + real-line `FZG` + Pareto left-tail ES, seam-aware HAC/MCS `n_boot=5000`, stationary-bootstrap `Z2`, panel Bregman Clark–West), `--exclude-tickers BSV` (`N=299`), seam-free Basel proxy, Fold-2 `GJR-GARCH` Fig. 3 recalibration at `lambda_pool=0.75`, scale-normalized CRPS in `OGM-GE`, decoupled 2D `[N, H]` `target_valid_mask`, frozen `paper_clean_300` `RobustExoScaler` zero-shot OOD inference, Tier R1 CPU baseline upgrades (`LightGBM-QR 400`, 3-fold `garch_x_rolling`, `AsymHAR-Skew-t`, `CAViaR-AS`, `QR-Ridge`), and `configs/` parity.
2. **Wave 5.2 (Stage 2 Hardening):** Calendar `date_idx[i] + h <= date_idx[t]` maturity (`28/28` `Val-2` scores at `Test[0]`), inference-only 23-bar embargo warmup, continuous `752`-day late-Dec MTM (`test_targets[-1, :, 1..9]`), ticker-keyed `terminal_state`, cause-specific `--exit-taxonomy-json` / `delisting_haircut_map` (`-0.30` NYSE / `-0.55` NASDAQ distress vs `0.0` M&A/rename/CSV-gap), Fisher-consistent `1.0 * r_t + 0.5 * lambda_div * ||w||_2^2` (+ 1-homogeneous `R_real,m(w)`) `Val-1` LoRA, rebalance-aligned `z_proj`, `max(r_raw, 0.0)` + optional delayed radius-space Conformal PID, `--execution-lag-bars {0, 1}`, daily 2021–2023 3M T-bill `rf_daily`, optional Itô drift, `bootstrap_reps=5000`, paired Ledoit–Wolf controls, Romano–Wolf stepdown, `DSR`/`MinTRL`/`MDES`, and 5-seed ensemble-return testing.
3. **Wave 5.3 (Remote Colab Execution — Zero Local Compute):** Re-executing `Sub-Wave 5.3A` (`N=299` Stage 1 OOS + symmetric Stage 2 matrix + qualitative figures), `Sub-Wave 5.3C-1` (Option 1 — Winter Supervisor Report `K=65` stratified OOD & distress stress panel), `Sub-Wave 5.3B` (`Tier R1` baselines), and `Sub-Wave 5.3C-2` (Option 2 — full `PIT-300` counterfactual).

---

## Decision

1. **All Waves 5.1 & 5.2 Code Hardening Landed & Verified:** Merged 7 disjoint worker branches via 2 Mode C `Gemini Neon (High)` adversarial audits (catching and fixing 5 real blockers before merge: `rf_daily` trading-day pace, `extract_track4_numbers.py` `rf_daily` subtraction, `ewma_shared` Fig. 3 precedence, rebalance-bar delisting haircut bypass, and dropped-ticker cash carryover) plus post-merge `oos_pipeline.py` `Z2` bootstrap alignment (`e0391e0`).
2. **100% Remote Google Colab Ultra Execution (`0.52%` CU Burn):** Following a local laptop OOM incident, 100% of training, inference, Stage 1 OOS, Stage 2 SOCP, and OOD/PIT counterfactual runs executed atomically on Colab Ultra (`v24-gpu` T4 for 9× `PatchTST-none` training & OOD inference -> `v24-highmem` 8-core 50 GB CPU for Stage 1 OOS, Stage 2 `n_boot=5000`, Tier R1, and PIT-300), harvesting JSON/NPZ/checkpoint artifacts immediately after each stage and unconditionally terminating all Colab runtimes (`0` active assignments).
   - **Colab Compute Units Accounting:** `B_start = 1375.74 CU`, `B_end = 1368.56 CU`, **`CU_used = 7.18 CU` (`0.52%` of initial balance; 48× below the `25%` = `343.94 CU` hard cap)**.
3. **Pre-Registered Pivot Rules #1–#3 Triggered & Enforced for Wave 5.4:**
   - **Rule #1 (LoRA Honesty):** Under clean `Val-1` LoRA (`emb=23`, 4D `build_causal_forecast_h_repr`), `Port-3_lora_cal4 vs Port-3` is strictly null (`PatchTST-none`: `ΔSR = -0.008, p = 0.4365, ρ = 0.99985, MDES = 0.028`; `GARCH-X`: `ΔSR = +0.006, p = 0.5033, ρ = 0.99990, MDES = 0.023`), while `GARCH-X Port-5 vs Port-4` gives a marginal `+0.025` SR (`p = 0.0292` unadjusted, `p_RW = 0.9978` vs `LW-Cap`). Under legacy `v1_champions` `Val-2` LoRA (`emb=0`, high-norm neural `h_repr`), `Port-5 vs Port-4` shows larger point shifts (`+0.175` to `+0.285`) that remain statistically non-significant (`p = 0.1434–0.3531`, `p_RW = 0.9738–0.9816`, `DSR <= 0.592`, `MinTRL >= 150 yr`).
   - **Rule #2 (`GARCH-X` Downstream Dominance):** Under primary `T+1 + rf_daily` (`5 bps`, locked `(5, 0.0, 10)`), `GARCH-X` leads on turnover (`0.161` vs `0.255–0.283`) and beats unadapted `PatchTST-none`, `AsymHAR`, `LightGBM-QR`, and `PatchTST+MSGCA` (`Port-3 SR = +0.166`, `Port-4 MaxDD = 12.33%`), while matching `TimeMixer+MSGCA` (`+0.170`) at `1.59×` lower turnover. Meanwhile, `PatchTST+MSGCA` maintains the sharpest Stage 1 overall `CalCRPS` (`0.024779`) and `h=1` left-tail `FZ0_h1` (`-3.1042`).
   - **Rule #3 (Nested `Val-2` Selection Alongside Locked Default):** Nested `Val-2` selection chooses `scale_ewma_lambda = 0.9` in `3/3` folds, cutting turnover `35%–56%` and lifting `GARCH-X Port-3` from `+0.166 -> +0.336` (`Port-4 MaxDD = 10.54%`) and `PatchTST+MSGCA s42 Port-3` from `+0.057 -> +0.206` (`Port-4 MaxDD = 11.84%`), exceeding `LW-Cap` in point SR while remaining inside the 3-year `MDES` (`p_RW = 0.978–0.988`).

---

## Grounding

- Conformal calibration & ACI: `[Gibbs_Candes_2021_Adaptive_Conformal_Inference.pdf]`, `[Romano_2019_CQR.pdf]`, `[Angelopoulos_2024_Conformal_PID_Control.pdf]`
- Tail scoring & econometric tests: `[Patton_2019_Dynamic_Semiparametric_Models_for_ES.pdf]`, `[Acerbi_Szekely_2014_Backtesting_ES.pdf]`, `[Wilson_2019_Harmonic_Mean_P_Value.pdf]`, `[Corsi_2009_HAR_RV.pdf]`, `[Engle_Manganelli_2004_CAViaR.pdf]`
- Multiple testing & portfolio inference: `[Ledoit_Wolf_2008_Robust_Performance_Hypothesis_Testing.pdf]`, `[Romano_Wolf_2005_Stepwise_Multiple_Testing.pdf]`, `[Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf]`, `[Shumway_1997_Delisting_Bias_CRSP.pdf]`
- Verified local modules: `src/evaluation/{asymmetric_cqr_aci,econometric_tests,stage1_scoring,oos_pipeline}.py`, `src/stage2/{contracts,covariance,conformal_set,lora_adapter,backtest}.py`, `src/models/{baselines_econometric,baselines_tabular}.py`, `src/data/{panel_dataset,selective_norm,stage1_cache,news_binding}.py`, `paper/scripts/{generate_vak_qualitative_figs,extract_track4_numbers}.py`.

---

## Empirical Metrics Tables (Exact Verified Artifacts — Zero Transcription From Logs)

### Table 1 — Stage 1 OOS (`N = 299`, `--exclude-tickers BSV`, `725` days, `Hommel`, `gamma = 0.005`, `lambda_pool = 0.75`, `n_boot = 5000`)

| Model | Seeds | Artifact (`artifacts/runs/`) | RawCRPS | CalCRPS | CalWQL | CalFZ0 | CalFZ0 (`h=1`) | CalCov | MPIW | Left DQ Pass | Left `Z2` Boot |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | 5 | `v24_s1_oos_c299_champions_s{42..2024}` | `0.024774 ± 0.000010` | **`0.024779 ± 0.000013`** | **`0.36628`** | `-2.3212` | **`-3.1042`** | `90.31%` | `0.15592` | `96.70%` | `99.42%` |
| **`TimeMixer + MSGCA`** | 5 | `v24_s1_oos_c299_champions_s{42..2024}` | `0.024786 ± 0.000042` | `0.024792 ± 0.000037` | `0.36651` | `-2.3178` | `-3.0983` | `90.31%` | `0.15571` | `96.45%` | `99.29%` |
| **`PatchTST` (no news)** | 3 | `v24_s1_oos_c299_patchtst_none_3seed` | `0.024796 ± 0.000018` | `0.024804 ± 0.000017` | `0.36726` | `-2.3121` | `-3.0929` | `90.46%` | `0.15615` | `96.84%` | `99.33%` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `v24_s1_oos_c299_tier_r1_ext` | `0.024781` | `0.024811` | `0.36820` | `-2.3027` | `-3.0815` | `90.17%` | `0.15586` | `94.20%` | `99.55%` |
| **`GARCH-X` rolling (3 folds)** *(Tier R1)* | 1 | `v24_s1_oos_c299_garch_x_rolling` | `0.024808` | `0.024812` | `0.36650` | `-2.3291` | `-3.0997` | `90.29%` | `0.15394` | **`97.32%`** | `97.88%` |
| **`GARCH-X` frozen** | 1 | `v24_s1_oos_c299_econ_core` | `0.024836` | `0.024838` | `0.36669` | **`-2.3327`** | `-3.1027` | `90.42%` | **`0.15389`** | `97.21%` | `96.10%` |
| **`LightGBM-QR` 400 (`volmacro`)** *(Tier R1)* | 1 | `v24_s1_oos_c299_tier_r1_ext` | `0.024924` | `0.024938` | `0.36988` | `-2.2628` | `-3.0581` | `89.71%`† | `0.15524` | `84.06%` | `99.00%` |
| **`GJR-GARCH` frozen** | 1 | `v24_s1_oos_c299_econ_core` | `0.025014` | `0.025028` | `0.38405` | `-2.2906` | `-3.0564` | `90.76%` | `0.16017` | `96.10%` | `99.11%` |
| **`QR-Ridge` (`L=60`)** *(Tier R1)* | 1 | `v24_s1_oos_c299_tier_r1_ext` | `0.025553` | `0.025585` | `0.37927` | `-2.1875` | `-2.9901` | `90.40%` | `0.16201` | `85.06%` | **`99.67%`** |

*Note: All 14 `v24_s1_oos_c299_*` reports verify `cal_fz0_clipped_rate = 0.0`, Basel `red_zone_share = 0.0`, `n_tickers = 299`. †`LightGBM-QR 400` lands `0.29 pp` below nominal `90%`. Clean `gamma = 0.0` `lambda_pool` sweep (`v24_s1_oos_c299_gamma0_lam*_s42`): `lam=0.0 -> 0.50 -> 0.75 -> 1.00` gives `Cov = 89.62% -> 90.08% -> 90.05% -> 89.83%`, `MPIW = 0.16041 -> 0.15559 -> 0.15318 -> 0.15076`, `DQ_L = 95.65% -> 97.21% -> 96.88% -> 94.76%`, `Z2Boot = 99.78% -> 99.55% -> 97.21% -> 93.87%`. Regenerated qualitative figures: `artifacts/runs/v24_qualitative_figs/{fig_stage1_densities,fig_stage1_fans_10d}.png`.*

---

### Table 2 — Stage 2 Symmetric `N = 299` Matrix (`752` Continuous Days, `T+1` Execution + Daily 3M T-Bill `rf_daily` `2.40%/yr`, `5 bps`, `n_boot = 5000`)

| Group (`artifacts/runs/v24_ensemble_romano_wolf_summary.json`) | Protocol (`emb` / LoRA) | `LW-Cap` SR | `Port-3` SR (TO) | `Port-3+LoRA` SR (`Δ`, `p`) | `Port-4` SR (MDD) | `Port-5` SR (MDD; `Δ vs P4`, `p`) | `p_RW` (P5 vs `LW-Cap`) | `DSR` (P5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`GARCH-X`** (locked `5, 0.0, 10`) | `emb=23` / `val1` (4D) | `+0.221` | **`+0.166`** (`0.161`) | `+0.172` (`+0.006`, `0.503`) | `+0.154` (`12.33%`) | `+0.178` (`12.29%`; `+0.025`, `0.029`) | `0.9978` | `0.498` |
| **`GARCH-X` Nested `Val-2`** | `emb=23` / `val1` (4D) | `+0.253` | **`+0.336`** (`0.104`) | **`+0.337`** (`+0.001`, `0.933`) | `+0.307` (**`10.54%`**) | `+0.295` (`10.72%`; `-0.012`, `0.356`) | `0.9876` | `0.582` |
| **`PatchTST` (no news, 3-seed)** | `emb=23` / `val1` (4D) | `+0.221` | `+0.112` (`0.255`) | `+0.105` (`-0.008`, `0.437`) | `+0.117` (`15.21%`) | `+0.130` (`14.91%`; `+0.013`, `0.110`) | `0.9928` | `0.443` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | `emb=23` / no LoRA | `+0.221` | `+0.115` (`0.283`) | — | `+0.073` (`16.00%`) | — | `0.9792` *(P4)* | — |
| **`LightGBM-QR` 400** *(Tier R1)* | `emb=23` / no LoRA | `+0.221` | `+0.092` (`0.260`) | — | `+0.049` (`15.40%`) | — | `0.9570` *(P4)* | — |
| **`PatchTST + MSGCA` (5-seed)**‡ | `emb=0` / `val2` (neural) | `+0.181`‡ | `+0.044` (`0.280`) | `+0.220` (`+0.177`, `0.295`) | `+0.016` (`16.05%`) | `+0.300` (`12.67%`; `+0.285`, `0.143`) | `0.9816` | `0.535` |
| **`TimeMixer + MSGCA` (5-seed)**‡ | `emb=0` / `val2` (neural) | `+0.181`‡ | `+0.170` (`0.256`) | `+0.306` (`+0.136`, `0.416`) | `+0.173` (`13.94%`) | **`+0.348`** (`12.83%`; `+0.175`, `0.353`) | `0.9738` | `0.592` |
| **`PatchTST + MSGCA` Nested (s42)**‡ | `emb=0` / `val2` (neural) | `+0.181`‡ | `+0.206` (`0.125`) | `+0.332` (`+0.126`, `0.485`) | `+0.229` (`11.84%`) | `+0.337` (`12.88%`; `+0.109`, `0.616`) | `0.9744` | `0.589` |

*Reference `1/N` (`equal_weight_1_n`, `5 bps`, `T+1 + rf_daily`): `NetSR = +0.512`, `AnnRet = +10.57%`, `Vol = 18.14%`, `MaxDD = 20.45%`, `CVaR5 = 2.51%`. Reference `T+0 + rf=0` (`5 bps`): `1/N +0.620`, `GARCH-X Port-3 +0.347` (`LWCap +0.364`), `PatchTST+MSGCA s42 Port-3 +0.336 / Port-5 +0.620` (`LWCap +0.314`). Radius-PID (`_pid`) remained numerically stable (`GARCH-X P3 +0.166`, `PatchTST+MSGCA s42 P5 +0.311`).*

> **‡Mandatory Asymmetric-Protocol Disclosure (`Mode B Audit Finding #1`):** Legacy `v1_champions` (`PatchTST+MSGCA`, `TimeMixer+MSGCA`) lacked saved `embargo_predictions.pt` (`fold1_emb = 0`) and `val1_predictions.pt` (`lora_fit_split = "val2"`, `n_lora = 52–53, n_warm = 28`), and fed high-norm saved neural `h_repr` into LoRA (`r_jnt` jumps `3.2×–3.3×`, `rho = 0.953–0.969`, `MDES = 0.40–0.50`, shifting identical `LW-Cap` by `-0.040` SR from `+0.221` to `+0.181`). Newly exported `PatchTST-none`/`GARCH-X`/`AsymHAR`/`LightGBM` bundles include `emb=23` + `val1` LoRA (`n_lora = 102–103, n_warm = 126–127`, 4D forecast `h_repr`, `rho = 0.99985–0.99990`, `MDES = 0.023–0.028`). **Wave 5.4 manuscripts MUST footnote this protocol split explicitly and NEVER conflate the two LoRA regimes.**

---

### Table 3 — Zero-Retrain OOD & Non-Survivor Stress Tests (`Sub-Wave 5.3C-1` Winter Report & `Sub-Wave 5.3C-2` `PIT-300`)

#### 3A. `Sub-Wave 5.3C-1` (`K = 65` Strictly Unseen OOD Panel, `0/65` Overlap with `c300`, Frozen `RobustExoScaler`)
- **FNSPID `2020-07-02` Truncation Disclosure (`manifest_ood_53c1.json`):** Classical 2020–2023 delisted names (`CHK, WLL, FRC, SBNY, BBBY, REV, TWTR, ATVI, TIF, XLNX, CTXS, ...` — `17` distress + `15` M&A) terminate on/before `2020-07-02` (`0` OOS bars) in FNSPID. `5.3C-1` therefore evaluates `65` genuinely 2021–2023 OOS-active unseen tickers: **Bucket A** (`23` distress/Ch.11/bank-failure names incl. `PACW -55%` halted `2023-11-30`, `WMC -30%`, `FTCH, TUP, TWOU, BIG, SPWR, HTZ, CRC, VAL, CBL, NE, CVNA, PTON, BYND, ...`), **Bucket B** (`12` M&A/exits at `0%` incl. `VMW, GHL`), and **Bucket C** (`30` rank `301–400` unseen survivors).
- **Stage 1 Zero-Shot OOS (`v24_s1_oos_ood53c1_*`):**
  - Full `K=65`: `PatchTST-none (s42)` `CalCRPS = 0.037113`, `Cov = 90.41%`, `Z2Boot = 95.38%`; `GARCH-X` `0.037323`, `90.45%`, `95.38%`; `AsymHAR` `0.037080`, `89.93%`.
  - **Bucket A (Distress, `23` names):** `PatchTST-none` `CalCov = 89.92%–90.19%`, `mean_spread_h10 = 0.1294` (`1.92×` Bucket C `0.0673`; `2.42×` Bucket B `0.0534`). Unconstrained inverse-spread-variance signal diagnostic (`pre_halt_deallocation_summary.json`): Bucket A share drops `35.57% -> 1.39%` (`25.6×` de-allocation; caveat: unconstrained proxy concentrates `92.13%` in low-vol Bucket B, whereas Stage 2 SOCP enforces `w_max = 5%`).
- **Stage 2 Stress Backtest (`T+1 + rf_daily`, `5 bps`, `9` Fold-3 exit events incl. `PACW -55%`, `WMC -30%`):**

| Strategy (`OOD 5.3C-1`, `K=65`, `5 bps`) | NetSR | AnnRet | AnnVol | MaxDD | CVaR (5%) | Avg TO |
|---|---:|---:|---:|---:|---:|---:|
| **`1/N` (`equal_weight_1_n`)** | `-0.249` | `-7.34%` | `26.32%` | `46.96%` | `3.48%` | `0.030` |
| **`LW-Cap`** | `+0.130` | `+3.27%` | `15.41%` | `27.72%` | `2.24%` | `0.044` |
| **`PatchTST-none` (3-seed) `Port-4`** | `-0.029` | **`+1.48%`** | `11.04%` | **`20.20%`** | `1.56%` | `0.148` |
| **`GARCH-X` `Port-4`** | **`+0.000`** | **`+1.84%`** | **`10.75%`** | **`19.03%`** | **`1.54%`** | `0.104` |

#### 3B. `Sub-Wave 5.3C-2` (`PIT-300` Counterfactual: `218` Survivor Overlap + `82` Excluded Fold-1 Tickers)
- **Exit Taxonomy (`exit_taxonomy_pit300.json`):** `218` `survivor_overlap`, `62` `fnspid_csv_gap`, `11` `ma_buyout`, `7` `ticker_rename`, `2` `distress_bankruptcy` (`WLL, CHK`).
- **Non-Null `abs_delta` (`artifacts/runs/pit_300/pit300_survivorship_delta.json`):** `survivor_mean_loss = 0.023068`, `point_in_time_masked_mean_loss = 0.023059`, `excluded82_active_mean_loss = 0.021044`, **`abs_delta = 9.05e-6` (`-0.039%`)**, `n_valid_obs_excluded82 = 710` (driven solely by `VMW` — the single excluded Fold-1 ticker active in FNSPID 2021–2023; the other `81/82` terminate by `2020-07-02`).
- **Stage 2 `PIT-300` (`5 bps`, `T+1 + rf_daily`):** `1/N` `+0.545`, `LW-Cap` `+0.411/+0.414`, `PatchTST-none Port-4` `+0.266` (`MDD 14.48%`), `GARCH-X Port-4` `+0.345` (`MDD 12.11%`) / `Port-5` `+0.360`. Higher SR than `Survivor-299` reflects narrowing active membership to `218` pre-2020 top-liquidity mega-caps + `VMW`, confirming why `5.3C-1` is required to stress-test actual 2021–2023 financial distress.

---

## Rejected Alternatives

- **Local CPU Experiment Execution:** Rejected after a local laptop OOM crash terminated `quickshell` + IDE; 100% of runs moved to Colab Ultra with incremental harvesting.
- **Full `Tier R3` Neural GPU Retrain:** Rejected (`0` justification from pre-submission audit; `Tier R0/R1/OOD` + `PatchTST-none` 9-job retrain solved all symmetric & OOD requirements at `7.18 CU`).
- **Conflating `v1_champions` `val2` Neural-`h_repr` LoRA with `val1` 4D-`h_repr` LoRA:** Rejected by Mode B audit (`#42`); separated transparently in Table 2 and deferred `v1_champions` `val1`/`embargo` CPU export to `GATE-5B`.

---

## Verification Results

- `uv run ruff check .`: **PASS (`0` errors)**
- `uv run mypy src/ --explicit-package-bases`: **PASS (`0` errors across `57` source files)**
- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -q --tb=short`: **PASS (`167 passed in 74.43s`)**
- Mode B Post-Experiment Audit (`Gemini Neon (High)` auditor `#42`): **`76/76` `v24_*` `summary.json` files `status="ok"`, `nan_detected=False`**; Strict No-Paper-Fixes Firewall **PASS (`0` unauthorized edits to `paper/vak_k1_ru/`, `paper/diplom_v3_ru/`, `docs/report/`, `README.md`, `AGENTS.md`)**.
- Colab Teardown Verification: `colab stop -s v24-highmem && colab sessions && colab usage` -> **`Active assignments: 0`, `Usage rate: 0.00/hr`, `1368.56 / 1375.74 CU` (`0.52%` consumed)**.

---

## Consequences & Deferred Items Ledger (`GATE-5A` vs `GATE-5B`)

- **`GATE-5A` (Winter Supervisor Report, VAK K1 `v2.4`, MIPT Thesis `v2.4`):** **GO for Wave 5.4** using `ADR-024` tables + `artifacts/runs/v24_*`, provided manuscripts enforce Pivot Rules #1–#3 and include the 3 mandatory disclosures (legacy `v1_champions` `emb=0 / val2-LoRA` asymmetry, `25.6×` unconstrained inverse-spread-variance diagnostic label, and `PIT-300` `VMW`-only `710`-obs boundary).
- **`GATE-5B` (ACM ICAIF / TMLR — Deferred Follow-Up Ledger):**
  1. Export `val1_predictions.pt` + `embargo_predictions.pt` for `v1_champions` (`PatchTST+MSGCA`, `TimeMixer+MSGCA`) on Colab (`0 GPU-hr` if checkpoints are available, or lightweight retrain) to achieve strict `emb=23 / val1-LoRA` symmetry.
  2. Run `v24` `N=299` `CAViaR-AS` direct-$h$ (vectorized/parallelized on Colab High-RAM) and `400`-tree `lgbm_qr_multimodal` (`mc > 0` 5D text SVD-PCA).
  3. Execute Wave 5.5 (`Tier R2`): `0-GPU` `D-1` (`--shift-news-days 1`) FNSPID `00:00:00 UTC` shift bound + optional `3`-seed `PatchTST+MSGCA` (`D-1`) and `TimeXer+MSGCA` (`OGM-GE` scale-normalized CRPS) GPU retrains on Colab GPU.
  4. Run final Dual-Track `/venue-review` (`>= 4.0/5`) + `/14-reviewer-gate` prior to English submission.
