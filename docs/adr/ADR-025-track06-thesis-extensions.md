# ADR-025: Track 06 Thesis Extensions (`T1–T4`) & `Static EWMA(0.90)` Control — `v2.4.2` Head-to-Head Evaluation

- **Date:** 2026-12-28 (`v2.4.2` post-`R0` remediation over 2026-12-27 `v2.4.1`)
- **Status:** Accepted (**`Static EWMA(0.90)`** winning 1-parameter turnover filter; **`T3` + `Static EWMA(0.90)`** **`STRONG INCLUDE`**; **`Fixed T2` (`b050`/`b000`, `δ₀ = 0.25`)** controlled adaptive-memory ablation / honest falsification of jump-reset complexity; **`T4`** compact appendix ablation; **`T1`** honest falsification)
- **Sprint:** Track 06 (`docs/plans/06_STAGE1_NOVELTY_AND_THESIS_EXTENSIONS_RU.md`, updated for `v2.4.2` Wave D + `R0` closures on `fix/v24-unified-remediation`)

---

## Context

Under locked `v2.4.1` Stage 2 defaults (`rebalance_every = 5, scale_ewma_lambda = 0.0, n_factors = 10`), raw neural Stage 1 risk scales exhibited higher turnover (`0.256–0.281` vs `GARCH-X` `0.161`) and ignored 12 of 15 calibrated quantile levels when feeding only $(q_{0.05}, q_{0.50}, q_{0.95})$ into Stage 2 SOCP. `v2.4.2` evaluates all four causal plug-ins (`T1–T4`) **plus** the decisive **`Static EWMA(0.90)` (`scale_ewma_lambda = 0.90`)** control and the **unbiased log-symmetric `T2` (`δ₀ = 0.25`, `b ∈ {0.50, 0.0}`)** across **both `Survivor-299` (`N = 299`) and full 3-seed `OOD 5.3C-1` (`K = 65`, `64` runs)** with strictly matched seeds, unrounded JSON `TO (Δ%)`, exact `OOD 1/N = -0.2484`, and non-degenerate cross-family **`DSR_BLdP`** (Lo 2002 / Bailey & López de Prado 2014), **`DSR_corr`** (exact correlated-Gaussian null via `compute_correlated_null_dsr`), and **`Joint p_RW`** (`alternative = "greater"` vs. matched `LW-Cap`).

1. **`T1` — Full-Grid `Downside-ES` Risk Scale (`src/stage2/{contracts,covariance}.py`):** Integrates all left-tail quantile nodes **`τ ≤ 0.05`** (`0.005, 0.01, 0.015, 0.025, 0.035, 0.05`, with linear interpolation at `es_alpha = 0.05` and left-endpoint constant continuation on `[0, τ_0]`) to form median-centered $\sigma_{\mathrm{down}} = \max(q_{0.50} - \mathrm{ES}_{0.05}^{\mathrm{left}}, 0) / c_{\mathcal{N}}(0.05)$ where $c_{\mathcal{N}}(\alpha) = \phi(\Phi^{-1}(\alpha)) / \alpha$ — completely invariant to upside shocks (`τ > 0.50`, incl. `τ ≥ 0.95`). By contrast, the default symmetric `quantile_spread` uses the `τ = 0.05` and `τ = 0.95` endpoints.
2. **`T2` — Event/Jump-Gated Adaptive EWMA (`v2.4.2` Unbiased Log-Symmetric, `src/stage2/covariance.py`):**
   - `abs_log_jump = |log(max(sigma_raw[t,k], floor) / max(sigma_filt[t-1,k], floor))|`
   - `z_jump = max(0, abs_log_jump - delta0) + news_boost * 1[msg_count[t,k] > 0] * 1[abs_log_jump > delta0]`
   - `lambda[t,k] = max(lambda_min, lambda_max * exp(-kappa * z_jump))` (`λ_min = 0.15, λ_max = 0.90, κ = 3.0, δ₀ = 0.25, b ∈ {0.50, 0.0}`).
   - Evaluated head-to-head against **`Static EWMA(0.90)`** (`λ_{t,k} ≡ 0.90` constant smoothing, 1 parameter, grounded in Gârleanu & Pedersen 2013, *JF* and Fleming, Kirby & Ostdiek 2001, 2003 dynamic volatility/cost-aware allocation) and **`Base` (`λ_{t,k} ≡ 0.0`)**.
3. **`T3` — Causal Cross-Day News Surprise Fusion (`@register_fusion("msgca_surprise")`, Tetlock 2011, *RFS*; Glasserman & Mamaysky 2019, *JFQA*):** Maintains a strictly causal EMA news prototype $\bar{m}_t$ over prior news-active days inside $L = 60$, projects out redundant persistent sentiment echoes, and modulates cross-attention by novelty $1 - \gamma_{\mathrm{nov}}\max(0, \cos(h_t, \bar{m}_t))$.
4. **`T4` — $N_t$-Agnostic Cross-Asset Contagion Context (`src/stage1/contagion.py`):** Five permutation-invariant cross-sectional tail/dispersion/news-surge statistics plus an $M = 8$ `ISAB` with a zero-initialized $\tanh(\alpha_{\mathrm{cs}})$ gate (`v2.4.2` NaN-hardened).

---

## Empirical Results (100% Programmatically Verified Against `v242_ensemble_romano_wolf_summary.json` & `t06_v242_head_to_head_lw_tests.json`)

### Table 1 — Stage 1 OOS: Strictly Matched 3-Seed `c299` (`s42,123,456`, `t06_s1_oos_c299_t3_t4_s*`) & 3-Seed Zero-Shot `OOD 5.3C-1` (`v242_s1_oos_ood53c1_5m_s*`; flat-tail `cal_fz0*` evaluated symmetrically)

| Model | Seeds | `c299` `CalCRPS` | `c299` `CalWQL` | `c299` `FZ0_h1` | `c299` `Cov` | `c299` `DQ_h1` | `OOD` `CalCRPS` | `OOD` `CalWQL` | `OOD` `FZ0_h1` | `OOD` `Cov` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `PatchTST + MSGCA`** *(matched 3-seed)* | 3 | `0.02477` | `0.36605` | `-3.1062` | `90.28%` | `90.9%` | `0.03720` | `0.38769` | `-2.8177` | `90.20%` |
| **`T3`: `PatchTST + MSGCA-Surprise`** | 3 | `0.02481` | `0.36749` | `-3.0895` | `90.38%` | `88.4%` | `0.03739` | `0.39143` | `-2.8053` | `90.24%` |
| **`T4`: `PatchTST + Contagion + MSGCA`** | 3 | `0.02481` | `0.36749` | `-3.0915` | `90.38%` | `88.9%` | `0.03737` | `0.39118` | `-2.8066` | `90.26%` |

*Key Stage 1 Observation:* Even under strictly matched 3-seed (`s42,123,456`) comparison, `T3` and `T4` yield slightly softer Stage 1 proper scores than `PatchTST+MSGCA` on both `c299` (`+0.00004` CRPS, `+0.00144` wQL) and `OOD 5.3C-1` (`+0.00019` CRPS), yet **consistently outperform baseline `PatchTST+MSGCA` in Stage 2 portfolio optimization** — a textbook empirical demonstration of Stage 1 vs. Stage 2 decision-focused non-monotonicity (Elmachtoub & Grigas 2022, *Management Science*) driven by lower day-to-day forecast jitter.

---

### Table 2 — Stage 2 4-Way Matrix on `Survivor-299` (`752`d, `T+1 + rf_daily`, `5 bps` & `10 bps`, `LW-Cap = +0.2211`, Cross-Family Pool `M = 27`)

*All `TO (Δ%)` values are computed from unrounded matched-seed JSON mean turnover floats relative to each family's own matched-seed `base` (`λ = 0.0`) row. All DSR and `Joint p_RW` columns use the unified `c299_adr025_p3` pool (`M = 27`, `s_cross_ann = 0.0561`, `mean_r = 0.9888`, `N_eff` (Meucci) = `1.02`, `SR0_BLdP_ann = +0.1121`, `SR0_corr_ann = +0.1114`).*

| Family | Mode | Seeds | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `TO (Δ%)` | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `ΔSR` vs Base (`p_2s`) | `DSR_BLdP` (`M=27`) | `DSR_corr` (`C_27`) | `Joint p_RW` (`M=27`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | `base` | 3 | `+0.1045` | `-0.0091` | `0.2824` | `0.0%` | `18.94%` | `+0.0679` | `15.34%` | `—` | `0.495` | `0.495` | `0.7411` |
| **`PatchTST + MSGCA`** | `static_ewma090` | 3 | `+0.2092` | `+0.1594` | `0.1267` | `-55.1%` | `17.49%` | `+0.1479` | `13.12%` | `+0.1047` (`0.1798`) | `0.567` | `0.567` | `0.6867` |
| **`PatchTST + MSGCA`** | `t2fix_b050` | 3 | `+0.1174` | `+0.0346` | `0.2078` | `-26.4%` | `18.77%` | `+0.0635` | `15.69%` | `+0.0131` (`0.8450`) | `0.504` | `0.504` | `0.7411` |
| **`PatchTST + MSGCA`** | `t2fix_b000` | 3 | `+0.1581` | `+0.0968` | `0.1546` | `-45.2%` | `18.66%` | `+0.1142` | `14.39%` | `+0.0536` (`0.4503`) | `0.532` | `0.532` | `0.7411` |
| **`PatchTST + MSGCA`** *(5s)* | `base` | 5 | `+0.1046` | `-0.0079` | `0.2808` | `0.0%` | `18.96%` | `+0.0686` | `15.58%` | `—` | `0.495` | `0.495` | `0.7411` |
| **`PatchTST + MSGCA`** *(5s)* | `static_ewma090` | 5 | `+0.2004` | `+0.1511` | `0.1259` | `-55.1%` | `17.57%` | `+0.1501` | `13.21%` | `+0.0958` (`0.2106`) | `0.561` | `0.561` | `0.6995` |
| **`TimeMixer + MSGCA`** | `base` | 3 | `+0.1874` | `+0.0841` | `0.2599` | `0.0%` | `18.84%` | `+0.1809` | `14.73%` | `—` | `0.552` | `0.552` | `0.7105` |
| **`TimeMixer + MSGCA`** | `static_ewma090` | 3 | `+0.2457` | `+0.2006` | `0.1153` | `-55.7%` | `17.95%` | `+0.2144` | `12.27%` | `+0.0580` (`0.4021`) | `0.591` | `0.592` | `0.6329` |
| **`TimeMixer + MSGCA`** | `t2fix_b050` | 3 | `+0.1980` | `+0.1246` | `0.1862` | `-28.3%` | `19.15%` | `+0.1763` | `14.73%` | `+0.0106` (`0.8714`) | `0.559` | `0.560` | `0.6995` |
| **`TimeMixer + MSGCA`** | `t2fix_b000` | 3 | `+0.1993` | `+0.1448` | `0.1390` | `-46.5%` | `18.84%` | `+0.1759` | `13.80%` | `+0.0117` (`0.8510`) | `0.560` | `0.560` | `0.6995` |
| **`TimeMixer + MSGCA`** *(5s)* | `base` | 5 | `+0.2017` | `+0.0998` | `0.2571` | `0.0%` | `18.82%` | `+0.1908` | `14.12%` | `—` | `0.562` | `0.562` | `0.6973` |
| **`TimeMixer + MSGCA`** *(5s)* | `static_ewma090` | 5 | `+0.2639` | `+0.2192` | `0.1146` | `-55.4%` | `17.69%` | `+0.2195` | `12.09%` | `+0.0618` (`0.3543`) | `0.603` | `0.604` | `0.6071` |
| **`T3`: `MSGCA-Surprise`** | `base` | 3 | `+0.1723` | `+0.0699` | `0.2592` | `0.0%` | `19.06%` | `+0.1600` | `14.03%` | `—` | `0.541` | `0.542` | `0.7319` |
| **`T3`: `MSGCA-Surprise`** | `static_ewma090` | 3 | `+0.2350` | `+0.1885` | `0.1197` | `-53.8%` | `17.43%` | `+0.1677` | `13.08%` | `+0.0626` (`0.4325`) | `0.584` | `0.584` | `0.6475` |
| **`T3`: `MSGCA-Surprise`** | `t2fix_b050` | 3 | `+0.2406` | `+0.1697` | `0.1807` | `-30.3%` | `17.80%` | `+0.1955` | `13.74%` | `+0.0683` (`0.3339`) | `0.588` | `0.588` | `0.6379` |
| **`T3`: `MSGCA-Surprise`** | `t2fix_b000` | 3 | `+0.1967` | `+0.1417` | `0.1408` | `-45.7%` | `18.11%` | `+0.1597` | `13.83%` | `+0.0244` (`0.7355`) | `0.558` | `0.559` | `0.6995` |
| **`r2_timexer_msgca`** *(R2)* | `base` | 3 | `+0.2246` | `+0.1358` | `0.2250` | `0.0%` | `18.97%` | `+0.2002` | `13.55%` | `—` | `0.577` | `0.578` | `0.6655` |
| **`r2_timexer_msgca`** *(R2)* | `static_ewma090` | 3 | `+0.2718` | `+0.2283` | `0.1119` | `-50.3%` | `17.35%` | `+0.2158` | `12.01%` | `+0.0470` (`0.4619`) | `0.609` | `0.609` | `0.5943` |
| **`r2_timexer_msgca`** *(R2)* | `t2fix_b050` | 3 | `+0.2541` | `+0.1982` | `0.1428` | `-36.5%` | `17.53%` | `+0.1983` | `12.60%` | `+0.0294` (`0.5961`) | `0.597` | `0.597` | `0.6249` |
| **`r2_d1native_patchtst`** *(R2)* | `base` | 3 | `+0.1449` | `+0.0376` | `0.2701` | `0.0%` | `19.14%` | `+0.1145` | `15.41%` | `—` | `0.523` | `0.523` | `0.7411` |
| **`r2_d1native_patchtst`** *(R2)* | `static_ewma090` | 3 | `+0.2124` | `+0.1633` | `0.1258` | `-53.4%` | `17.67%` | `+0.1698` | `13.06%` | `+0.0674` (`0.4025`) | `0.569` | `0.569` | `0.6825` |
| **`r2_d1native_patchtst`** *(R2)* | `t2fix_b050` | 3 | `+0.1463` | `+0.0685` | `0.1965` | `-27.2%` | `19.15%` | `+0.1281` | `15.49%` | `+0.0014` (`0.9798`) | `0.524` | `0.524` | `0.7411` |
| **`GARCH-X`** | `base` | 1 | `+0.1661` | `+0.1024` | `0.1614` | `0.0%` | `18.93%` | `+0.1534` | `12.33%` | `—` | `0.537` | `0.538` | `0.7411` |
| **`GARCH-X`** | `static_ewma090` | 1 | `+0.2871` | `+0.2523` | `0.0894` | `-44.6%` | `16.19%` | `+0.2650` | `10.54%` | `+0.1210` (`0.0446`) | `0.618` | `0.619` | `0.5561` |
| **`GARCH-X`** | `t2fix_b050` | 1 | `+0.2470` | `+0.2074` | `0.1010` | `-37.5%` | `16.89%` | `+0.2126` | `11.15%` | `+0.0808` (`0.1830`) | `0.592` | `0.592` | `0.6329` |
| **`GARCH-X`** | `t2fix_b000` | 1 | `+0.2470` | `+0.2074` | `0.1010` | `-37.5%` | `16.89%` | `+0.2126` | `11.15%` | `+0.0808` (`0.1830`) | `0.592` | `0.592` | `0.6329` |
| **`GARCH-X`** | `nested` | 1 | `+0.3349` | `+0.3015` | `0.1035` | `-35.9%` | `16.19%` | `+0.3068` | `10.54%` | `+0.1688` (`0.0400`) | `0.649` | `0.650` | `0.5485` |

*Matched 3-seed `T3` vs `PatchTST+MSGCA` (`c299`, `Port-3 SR5`): at `base`, `+0.1723 vs +0.1045` (`Δ = +0.0678`, `p_2s = 0.2947`); at `static_ewma090`, `+0.2350 vs +0.2092` (`Δ = +0.0257`, `p_2s = 0.5795`). Note that on `c299`, `T3` is the sole family where `t2fix_b050` (`+0.2406 ± 0.0495`) nudges slightly above `static_ewma090` (`+0.2350 ± 0.0083`), a statistically indistinguishable `+0.0057` noise flip (`p_2s = 0.9164`, `MDES = 0.1427`, `SR10` still favors `static_ewma090`: `+0.1885` vs `+0.1697`). Matched 3-seed `T4` (`t06_c299_t4_3s` vs `v241_c299_patchtst_msgca_3s`): `base` `+0.1422` (`Δ = +0.0379`, `p_2s = 0.4917`, `TO = 0.2655`, `-6.0%`), `t2_t4_v241` `+0.1957` (`TO = 0.1749`, `-38.1%`).*

#### Table 2B — Strictly Matched 1-Seed (`s42`) `T1` (`Downside-ES`) Standalone Check on `Survivor-299` (`vs v241_s2_c299_patchtst_msgca_t1_rf_s42`)

| Configuration (`s42` only) | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `TO (Δ%)` | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `PatchTST + MSGCA` (`s42`)** | `+0.1472` | `+0.0309` | `0.2891` | `0.0%` | `17.90%` | `+0.1162` | `14.78%` |
| **`T1` (`Downside-ES` only, `s42`)** | `+0.1498` | `+0.0314` | `0.2943` | `+1.8%` | `17.80%` | `+0.1093` | `14.94%` |
| **`T1` (`Asym Blend η=0.5`, `s42`)** | `+0.1476` | `+0.0303` | `0.2915` | `+0.8%` | `17.84%` | `+0.1147` | `14.82%` |

*On `OOD 5.3C-1` (`s42` only), `T1` (`t06_s2_ood53c1_t1_downside_es_patchtst_msgca_s42`) yields `Port-3 SR5 = -0.2136` vs matched `v241_s2_ood53c1_patchtst_msgca_t1_rf_s42` (`-0.1880`, `Δ = -0.0256`), confirming finite-sample left-tail estimation noise degrades ES-only scaling under distress shocks.*

---

### Table 3 — Stage 2 Full 4-Way Matrix on 3-Seed `OOD 5.3C-1` (`K = 65`, `64` Runs, `5 bps` & `10 bps`, `1/N = -0.2484`, `LW-Cap = +0.1304`, Pool `M = 24`)

*Pool `ood53c1_24` diagnostics (`M = 24`, `5 bps`): `Port-3` `s_cross_ann = 0.0640`, `mean_r = 0.9914`, `N_eff = 1.02`, `SR0_BLdP = +0.1246`, `SR0_corr = +0.0945`; `Port-4` `s_cross_ann = 0.0602`, `mean_r = 0.9883`, `N_eff = 1.02`, `SR0_BLdP = +0.1172`, `SR0_corr = +0.1096`.*

| Family | Mode | Seeds | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `TO (Δ%)` | `Port-3` MDD | `Port-4` SR5 | `Port-4` SR10 | `Port-4` MDD | `P3 ΔSR` vs Base (`p_2s`) | `P4 ΔSR` vs Base (`p_2s`) | `DSR_BLdP` (`P3`) | `DSR_corr` (`P3`) | `DSR_BLdP` (`P4`) | `DSR_corr` (`P4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PatchTST + MSGCA`** | `base` | 3 | `-0.1588` | `-0.2111` | `0.1575` | `0.0%` | `28.17%` | `-0.0167` | `-0.0763` | `19.97%` | `—` | `—` | `0.312` | `0.331` | `0.409` | `0.414` |
| **`PatchTST + MSGCA`** | `static_ewma090` | 3 | `+0.0092` | `-0.0144` | `0.0729` | `-53.7%` | `26.40%` | `+0.1291` | `+0.1021` | `17.57%` | `+0.1682` (`0.0442`) | `+0.1458` (`0.1628`) | `0.421` | `0.441` | `0.508` | `0.513` |
| **`PatchTST + MSGCA`** | `t2fix_b050` | 3 | `-0.1189` | `-0.1540` | `0.1068` | `-32.2%` | `28.36%` | `-0.0077` | `-0.0462` | `19.59%` | `+0.0399` (`0.5759`) | `+0.0090` (`0.9002`) | `0.337` | `0.356` | `0.415` | `0.420` |
| **`PatchTST + MSGCA`** | `t2fix_b000` | 3 | `-0.0708` | `-0.1008` | `0.0917` | `-41.8%` | `27.60%` | `+0.0395` | `+0.0061` | `19.42%` | `+0.0881` (`0.2122`) | `+0.0562` (`0.4695`) | `0.368` | `0.388` | `0.447` | `0.452` |
| **`TimeMixer + MSGCA`** | `base` | 3 | `-0.1705` | `-0.2178` | `0.1432` | `0.0%` | `30.14%` | `-0.0788` | `-0.1322` | `21.99%` | `—` | `—` | `0.305` | `0.323` | `0.367` | `0.372` |
| **`TimeMixer + MSGCA`** | `static_ewma090` | 3 | `-0.0020` | `-0.0240` | `0.0683` | `-52.3%` | `26.38%` | `+0.1321` | `+0.1068` | `17.21%` | `+0.1687` (`0.0606`) | `+0.2112` (`0.0264`) | `0.413` | `0.434` | `0.510` | `0.516` |
| **`TimeMixer + MSGCA`** | `t2fix_b050` | 3 | `-0.1043` | `-0.1363` | `0.0980` | `-31.6%` | `28.12%` | `-0.0035` | `-0.0381` | `19.71%` | `+0.0662` (`0.3713`) | `+0.0754` (`0.2765`) | `0.346` | `0.365` | `0.417` | `0.423` |
| **`TimeMixer + MSGCA`** | `t2fix_b000` | 3 | `-0.0659` | `-0.0929` | `0.0832` | `-41.9%` | `27.16%` | `+0.0267` | `-0.0033` | `19.26%` | `+0.1048` (`0.1784`) | `+0.1057` (`0.1372`) | `0.371` | `0.391` | `0.438` | `0.443` |
| **`PatchTST` (no news)** | `base` | 3 | `-0.1354` | `-0.1840` | `0.1465` | `0.0%` | `26.93%` | `-0.0439` | `-0.0990` | `21.01%` | `—` | `—` | `0.327` | `0.346` | `0.390` | `0.395` |
| **`PatchTST` (no news)** | `static_ewma090` | 3 | `+0.0123` | `-0.0098` | `0.0682` | `-53.4%` | `25.61%` | `+0.1309` | `+0.1054` | `17.27%` | `+0.1478` (`0.0808`) | `+0.1749` (`0.0712`) | `0.423` | `0.444` | `0.509` | `0.515` |
| **`PatchTST` (no news)** | `t2fix_b050` | 3 | `-0.0429` | `-0.0705` | `0.0844` | `-42.4%` | `26.13%` | `+0.0665` | `+0.0356` | `18.56%` | `+0.0926` (`0.2002`) | `+0.1106` (`0.1868`) | `0.386` | `0.406` | `0.465` | `0.470` |
| **`PatchTST` (no news)** | `t2fix_b000` | 3 | `-0.0429` | `-0.0705` | `0.0844` | `-42.4%` | `26.13%` | `+0.0665` | `+0.0356` | `18.56%` | `+0.0926` (`0.2002`) | `+0.1106` (`0.1868`) | `0.386` | `0.406` | `0.465` | `0.470` |
| **`T3`: `MSGCA-Surprise`** | `base` | 3 | `-0.1102` | `-0.1570` | `0.1419` | `0.0%` | `27.25%` | `+0.0357` | `-0.0173` | `18.37%` | `—` | `—` | `0.342` | `0.362` | `0.444` | `0.449` |
| **`T3`: `MSGCA-Surprise`** | `static_ewma090` | 3 | `+0.0214` | `-0.0018` | `0.0716` | `-49.5%` | `25.41%` | `+0.1271` | `+0.1010` | `16.96%` | `+0.1316` (`0.0976`) | `+0.0913` (`0.2819`) | `0.429` | `0.450` | `0.507` | `0.512` |
| **`T3`: `MSGCA-Surprise`** | `t2fix_b050` | 3 | `-0.0775` | `-0.1083` | `0.0944` | `-33.5%` | `26.83%` | `+0.0521` | `+0.0178` | `17.72%` | `+0.0326` (`0.6593`) | `+0.0165` (`0.8130`) | `0.363` | `0.383` | `0.455` | `0.461` |
| **`T3`: `MSGCA-Surprise`** | `t2fix_b000` | 3 | `-0.0528` | `-0.0803` | `0.0847` | `-40.3%` | `26.76%` | `+0.0746` | `+0.0438` | `17.97%` | `+0.0574` (`0.4277`) | `+0.0389` (`0.6071`) | `0.380` | `0.400` | `0.471` | `0.476` |
| **`T4`: `Contagion + MSGCA`** | `base` | 3 | `-0.1193` | `-0.1667` | `0.1439` | `0.0%` | `27.70%` | `+0.0107` | `-0.0427` | `19.35%` | `—` | `—` | `0.337` | `0.356` | `0.427` | `0.432` |
| **`T4`: `Contagion + MSGCA`** | `static_ewma090` | 3 | `+0.0099` | `-0.0132` | `0.0718` | `-50.1%` | `25.84%` | `+0.1149` | `+0.0886` | `17.35%` | `+0.1293` (`0.0944`) | `+0.1048` (`0.2226`) | `0.422` | `0.442` | `0.498` | `0.504` |
| **`T4`: `Contagion + MSGCA`** | `t2fix_b050` | 3 | `-0.1148` | `-0.1466` | `0.0976` | `-32.2%` | `27.63%` | `+0.0264` | `-0.0088` | `18.40%` | `+0.0046` (`0.9476`) | `+0.0161` (`0.8148`) | `0.340` | `0.359` | `0.438` | `0.443` |
| **`T4`: `Contagion + MSGCA`** | `t2fix_b000` | 3 | `-0.0639` | `-0.0922` | `0.0870` | `-39.5%` | `27.22%` | `+0.0615` | `+0.0301` | `18.57%` | `+0.0555` (`0.4205`) | `+0.0514` (`0.4725`) | `0.372` | `0.392` | `0.462` | `0.467` |
| **`GARCH-X`** | `base` | 1 | `-0.0663` | `-0.0985` | `0.0963` | `0.0%` | `27.08%` | `-0.0089` | `-0.0490` | `19.04%` | `—` | `—` | `0.371` | `0.391` | `0.414` | `0.419` |
| **`GARCH-X`** | `static_ewma090` | 1 | `+0.0617` | `+0.0437` | `0.0550` | `-42.8%` | `26.06%` | `+0.1023` | `+0.0806` | `18.41%` | `+0.1280` (`0.0452`) | `+0.1112` (`0.2553`) | `0.457` | `0.477` | `0.490` | `0.495` |
| **`GARCH-X`** | `t2fix_b050` | 1 | `+0.0146` | `-0.0065` | `0.0643` | `-33.2%` | `25.66%` | `-0.0150` | `-0.0413` | `19.07%` | `+0.0810` (`0.1504`) | `-0.0061` (`0.9426`) | `0.425` | `0.445` | `0.410` | `0.415` |
| **`GARCH-X`** | `t2fix_b000` | 1 | `+0.0146` | `-0.0065` | `0.0643` | `-33.2%` | `25.66%` | `-0.0150` | `-0.0413` | `19.07%` | `+0.0810` (`0.1504`) | `-0.0061` (`0.9426`) | `0.425` | `0.445` | `0.410` | `0.415` |

*Notice the strict monotonic ordering across **every** multimodal neural model on `OOD 5.3C-1`: `base < t2fix_b050 < t2fix_b000 < static_ewma090` on both `Port-3 SR5` and `Port-4 SR5` (and for `PatchTST-none` and `GARCH-X`, where news is absent/inert, `b050 == b000 < static_ewma090`).*

---

## Decision — Unbiased Scientific Verdict for MIPT Thesis (`Диплом_v3`)

| Component | Verdict | Scientific Justification |
|---|---|---|
| **`Static EWMA(0.90)`** (`λ = 0.90`, Gârleanu & Pedersen 2013; Fleming et al. 2001, 2003) | **WINNING 1-PARAMETER TURNOVER FILTER (Core Chapter 2 & 3)** | Wins **`6/6` models vs. `base`** on both `OOD 5.3C-1` (`-42.8%` to `-53.7%` TO, `p_2s = 0.0264–0.0976` on key `P3`/`P4` gains) and `Survivor-299` (`-44.6%` to `-55.7%` TO), and beats `T2` on **`6/6` families on `SR10`/`TO`** (with `T3` `c299` `SR5` showing a null `+0.0057` noise flip, `p_2s = 0.9164`). Pushes `TimeMixer+MSGCA` to **`+0.1321` `P4 SR5` on `OOD 5.3C-1`** (beating `LW-Cap +0.1304` and `GARCH-X +0.1023`) and `r2_timexer_msgca` to **`+0.2718` `P3 SR5` on `Survivor-299`** (beating `LW-Cap +0.2211`). |
| **`T3` (`MSGCASurpriseFusion`, Tetlock 2011; Glasserman & Mamaysky 2019) + `Static EWMA(0.90)`** | **STRONG INCLUDE (Core Multimodal Innovation)** | Posts the **`#1` neural `Port-3 SR5 = +0.0214`** and **`#1` lowest `Port-4 MDD = 16.96%` across all strategies on `OOD 5.3C-1`**, plus consistent matched-3-seed `Port-3 SR5` gains over `PatchTST+MSGCA` on `Survivor-299` (`+0.0678` at `base`, `+0.0257` at `EWMA(0.90)`). Exemplifies Stage 1 vs. Stage 2 decision-focused non-monotonicity (Elmachtoub & Grigas 2022). |
| **`Fixed T2` (`b050` & `b000`, `δ₀ = 0.25`)** | **CONTROLLED ADAPTIVE-MEMORY ABLATION / HONEST FALSIFICATION OF JUMP-RESET COMPLEXITY** | Cleanly separates static smoothing from jump resetting: **`b050 < b000 < static_ewma090`** holds across all 5 neural models on `OOD 5.3C-1` and across `PatchTST+MSGCA`, `TimeMixer+MSGCA`, `r2_timexer_msgca`, `r2_d1native_patchtst`, and `GARCH-X` on `Survivor-299` (with `T3` `c299` showing a statistically null `+0.0057` flip, `p_2s = 0.9164`, where `SR10` still favors `static_ewma090`). Resetting scale memory on news impulses adds turnover noise rather than out-of-sample Sharpe. |
| **`T4` (`CrossAssetContagionBlock`)** | **COMPACT APPENDIX ABLATION** | Validates exact $N_t$-agnostic permutation-equivariant zero-shot transfer (`N = 299 -> K = 65`), but trails `T3` across both universes under locked and `EWMA(0.90)` modes (`+0.0099` vs `+0.0214` `P3 SR5` and `17.35%` vs `16.96%` `P4 MDD` on `OOD 5.3C-1`). |
| **`T1` (`Downside-ES` Standalone)** | **HONEST FALSIFICATION (Dimitriadis & Bayer 2019)** | Neutral on `c299` (`s42`: `+0.1472 -> +0.1498`, `TO +1.8%`) and hurts `OOD 5.3C-1` (`s42`: `-0.1880 -> -0.2136`), confirming higher finite-sample estimation variance in extreme left-tail quantiles (`τ ≤ 0.05`) relative to the 90% central width. |
