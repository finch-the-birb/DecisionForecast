# DecisionForecast

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.13+](https://img.shields.io/badge/PyTorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hydra + uv](https://img.shields.io/badge/Config-Hydra%20%7C%20uv-89B4FA)](pyproject.toml)
[![Release v2.4.2 rev. R0](https://img.shields.io/badge/v2.4.2-rev.%20R0%20verified-2EA44F)](docs/adr/ADR-024-v24-unified-remediation-and-ood-stress.md)

**DecisionForecast (`v2.4.2` rev. `R0`)** is a causal two-stage research framework for multimodal distributional equity forecasting and conformal portfolio optimization on FNSPID (`N = 299` survivor-conditioned US equities/ADRs/REITs excluding bond ETF `BSV`; `82/300` non-survivor tickers dropped for 2015–2023 continuity; lookback `L = 60`, horizons `H = 10`, left-skewed quantile grid `Q = 15` over `0.005 .. 0.99`).

- **Stage 1 — Multimodal Distributional Forecasting:** Walk-forward splits (`purge = 9`, `embargo = 14`), `Selective RevIN` with causal `EWMA(span = 20)` scaling on endogenous channels only, `FinBERT` MIL news bags (`Set Transformer` / `Gated MIL` / `Mean`) with cosine deduplication and `OGM-GE` balancing, `DirectIQF` Student-*t* monotone quantile head with causal `HAR-v2` scale head, and pooled asymmetric `ewma_shared` `CQR` calibration (`gamma = 0.005`, `lambda_pool = 0.75`, Hommel `mc_samples = 2500`). **Stage 2 ingests raw Stage 1 quantiles `(q_0.05, q_0.50, q_0.95)` without double-conformalization.**
- **Stage 2 — Conformal SOCP Portfolio Optimization:** Model-agnostic Woodbury `K`-factor (`n_factors = 10`) Conformal SOCP (`src/stage2/`), continuous `752`-day December mark-to-market (`2021–2023`), `T+1` close execution with daily 3M T-bill `rf_daily`, symmetric `fold1_emb = 23 / val1`, `rebalance_every = 5`, `n_boot = 5000` (`block_len = 10`), 1-parameter `Static EWMA(0.90)` turnover control, `Val-1` Fisher-consistent bilevel LoRA evaluation, and joint Romano–Wolf stepdown / cross-family `DSR_BLdP` / `DSR_corr` / Meucci `N_eff` inference.

**Sources of truth:** [ADR-024](docs/adr/ADR-024-v24-unified-remediation-and-ood-stress.md) · [ADR-025](docs/adr/ADR-025-track06-thesis-extensions.md) · [STATE.md](docs/STATE.md) · [05_UNIFIED_V24_REMEDIATION_PLAN.md](docs/plans/05_UNIFIED_V24_REMEDIATION_PLAN.md)

---

## Stage 1 — Distributional Forecasting (`N = 299`, `725` OOS days, `2021–2023`)

Core neural families (`PatchTST + MSGCA`, `TimeMixer + MSGCA`, `PatchTST` no-news) are benchmarked alongside equal-info **Tier R1** baselines (`GARCH-X` rolling/frozen, `AsymHAR-Skew-t`, `LightGBM-QR 400`, `GJR-GARCH`, `CAViaR-AS`, `QR-Ridge`), **Tier R2** 3-seed retrains (`r2_timexer_msgca` with OGM-GE, `r2_d1native_patchtst_msgca`), and **Track 06** causal plugins (`T3` `MSGCASurpriseFusion`, `T4` `CrossAssetContagionBlock`).

| Model | Seeds | RawCRPS | CalCRPS | CalWQL | CalFZ0 (`h=1`) | CalCov | `DQ` (`h=1`) | `Z2` Boot (`h=1`) | `Z2` NonOv (`h=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PatchTST + MSGCA`** | 5 | `0.02477` | `0.02478` | `0.36628` | `-3.1042` | `90.31%` | `91.2%` | `99.7%` | `100.0%` |
| **`TimeMixer + MSGCA`** | 5 | `0.02479` | `0.02479` | `0.36651` | `-3.0983` | `90.31%` | `89.2%` | `99.5%` | `100.0%` |
| **`PatchTST + MSGCA` (`D-1` shift)** | 5 | `0.02479` | `0.02479` | `0.36668` | `-3.0989` | `90.30%` | `90.7%` | `99.8%` | `100.0%` |
| **`PatchTST` (no news)** | 5 | `0.02478` | `0.02480` | `0.36719` | `-3.0925` | `90.45%` | `90.8%` | `99.5%` | `100.0%` |
| **`GARCH-X` rolling (3 folds)** *(Tier R1)* | 1 | `0.02481` | `0.02481` | `0.36645` | `-3.1009` | `90.28%` | `93.6%` | `99.3%` | `100.0%` |
| **`AsymHAR-Skew-t`** *(Tier R1)* | 1 | `0.02478` | `0.02481` | `0.36820` | `-3.0806` | `90.17%` | `81.3%` | `100.0%` | `100.0%` |
| **`GARCH-X` frozen** | 1 | `0.02483` | `0.02483` | `0.36664` | `-3.1028` | `90.42%` | `93.0%` | `99.0%` | `100.0%` |
| **`LightGBM-QR` 400 (`multimodal`)** *(Tier R1)* | 1 | `0.02493` | `0.02492` | `0.37255` | `-3.0461` | `89.77%` | `55.2%` | `99.7%` | `100.0%` |
| **`LightGBM-QR` 400 (`volmacro`)** *(Tier R1)* | 1 | `0.02495` | `0.02494` | `0.37308` | `-3.0440` | `89.71%` | `53.5%` | `99.7%` | `100.0%` |
| **`GJR-GARCH` frozen** | 1 | `0.02501` | `0.02503` | `0.38405` | `-3.0564` | `90.76%` | `89.3%` | `99.7%` | `100.0%` |
| **`CAViaR-AS`** *(Tier R1)* | 1 | `0.02543` | `0.02541` | `0.37745` | `-3.0677` | `91.08%` | `88.0%` | `99.3%` | `100.0%` |
| **`QR-Ridge` (`L=60`)** *(Tier R1)* | 1 | `0.02569` | `0.02559` | `0.38390` | `-3.0665` | `90.40%` | `60.2%` | `99.7%` | `100.0%` |

- **Tier R2 3-seed retrains** (`s42,123,456` vs canonical `patchtst_msgca` `0.02477 / 0.36605 / -3.1062`, sole `h=1` `fz0` MCS survivor `3/3`): `r2_d1native_patchtst_msgca` (`0.02480 / 0.36697 / -3.0927`, `MCS h1.crps 1/3`, `h10.crps 3/3`) and `r2_timexer_msgca` (`0.02486 / 0.36837 / -3.0839`, `MCS h1.crps 1/3`, `h10.crps 3/3`).
- **Track 06 Stage 1** (matched 3-seed `s42,123,456`): `T3` `MSGCASurpriseFusion` (`c299` `0.02481 / 0.36749 / -3.0895`) and `T4` `CrossAssetContagionBlock` (`c299` `0.02481 / 0.36749 / -3.0915`).
- **Timestamp & calibration disclosures:** FNSPID timestamps are date-only `00:00:00 UTC` (`ADR-014`); both the 5-seed zero-GPU `D-1` inference shift bound and 3-seed native `D-1` retrain confirm minimal CRPS impact. `Z2 NonOv (h=10)` attains `100.0%` across `12/12` models because non-overlapping stride-10 Acerbi & Székely (2014) + Hommel (1983) subsampling leaves low finite-sample power (`n_sub ≈ 72`, `H_10 = 2.929`). Clean `gamma = 0.0` sweep confirms `lambda_pool = 0.75` as the `FZ0_h1` interior optimum (`-3.1126`).

---

## Stage 2 — Conformal SOCP Portfolio Optimization (`Survivor-299`, `752`d, `T+1 + rf_daily`)

Symmetric protocol across all fixed-schedule runs: `fold1_emb = 23 / val1`, `rebalance_every = 5`, `n_factors = 10`, `5 bps` (and `10 bps`) transaction costs, `n_boot = 5000`, `block_len = 10`. Reference baselines (`5 bps`, `rebalance_every = 5`): **`1/N` = `+0.5123`** (`MDD 20.45%`, `CVaR5 2.51%`, `TO 0.0214`), **`LW-Cap` = `+0.2211`** (`MDD 14.88%`, `CVaR5 1.69%`, `TO 0.0868`), `EWMA20 Risk Parity` = `+0.3278` (`MDD 19.19%`), `Hist MinCVaR Cap` = `+0.1864` (`MDD 22.38%`).

| Model / Control (`c299`, `M=20` pool) | Seeds | `LW-Cap` SR | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `Joint p_RW` | `DSR_BLdP` | `DSR_corr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r2_timexer_msgca` (base)** *(Tier R2)* | 3 | `+0.2211` | `+0.2246` | `+0.1358` | `0.2250` | `18.97%` | `+0.2002` | `13.55%` | `0.7035` | `0.561` | `0.566` |
| **`r2_timexer_msgca` (`EWMA 0.90`)** *(Tier R2)* | 3 | `+0.2211` | `+0.2718` | `+0.2283` | `0.1119` | `17.35%` | `+0.2158` | `12.01%` | `0.6215` | `0.593` | `0.598` |
| **`TimeMixer + MSGCA` (base)** | 5 | `+0.2211` | `+0.2017` | `+0.0998` | `0.2571` | `18.82%` | `+0.1908` | `14.12%` | `0.7379` | `0.546` | `0.551` |
| **`TimeMixer + MSGCA` (`EWMA 0.90`)** | 5 | `+0.2211` | `+0.2639` | `+0.2192` | `0.1146` | `17.69%` | `+0.2195` | `12.09%` | `0.6345` | `0.588` | `0.593` |
| **`GARCH-X` (base)** | 1 | `+0.2211` | `+0.1661` | `+0.1024` | `0.1614` | `18.93%` | `+0.1534` | `12.33%` | `0.7950` | `0.521` | `0.526` |
| **`GARCH-X` (`EWMA 0.90`)** | 1 | `+0.2211` | `+0.2871` | `+0.2523` | `0.0894` | `16.19%` | `+0.2650` | `10.54%` | `0.5895` | `0.603` | `0.608` |
| **`PatchTST + MSGCA` (`EWMA 0.90`)** | 5 | `+0.2211` | `+0.2004` | `+0.1511` | `0.1259` | `17.57%` | `+0.1501` | `13.21%` | `0.7397` | `0.545` | `0.550` |
| **`TimeMixer + MSGCA` Nested `Val-2`** | 5 | `+0.2292` | `+0.2619` | `+0.2130` | `0.1411` | `17.79%` | `+0.2631` | `12.10%` | `0.6455` | `0.587` | `0.592` |
| **`PatchTST + MSGCA` Nested `Val-2`** | 5 | `+0.2405` | `+0.2353` | `+0.1879` | `0.1359` | `17.57%` | `+0.1861` | `12.07%` | `0.7175` | `0.569` | `0.573` |
| **`GARCH-X` Nested `Val-2`** | 1 | `+0.2534` | `+0.3349` | `+0.3015` | `0.1035` | `16.19%` | `+0.3068` | `10.54%` | `0.5795` | `0.634` | `0.639` |

Key findings and pre-registered pivot rules ([ADR-024](docs/adr/ADR-024-v24-unified-remediation-and-ood-stress.md), [ADR-025](docs/adr/ADR-025-track06-thesis-extensions.md)):
- **`Static EWMA(0.90)` Turnover Control:** Cuts turnover **`-43%` to `-56%`** across every family (`c299`: `-44.6%` to `-55.7%`; `OOD`: `-42.8%` to `-53.7%`), beating `base` `6/6` on both universes. Unsmoothed `r2_timexer_msgca` (`+0.2246`) is the first neural model to beat `LW-Cap` (`+0.2211`) out of the box.
- **5-Seed `Nested Val-2` (post-`R-03`):** Selects strictly on `val2_port3_5bps_sharpe` with `val2_rf_daily`; matched `LW-Cap` varies across `+0.2211` (`146` reb.), `+0.2253` (`122` reb.), and `+0.2534` (`122` reb.).
- **Honest `Val-1` LoRA Rule #1 (`lora_lambda_real = 0.25`):** Under symmetric `emb=23 / val1` Fisher-consistent LoRA, `Port-3_lora_cal4 vs Port-3` shifts `PatchTST+MSGCA` `+0.1046 -> +0.1761` (`p_2s = 0.1300`), drops `TimeMixer+MSGCA` `+0.2017 -> +0.1031` (`p_2s = 0.0870`), and is null on `PatchTST-none` (`p_2s = 0.6341`) and `GARCH-X` (`p_2s = 0.5001`) — reported honestly as a non-universal, architecture-sensitive refinement.
- **Multiple-Testing Diagnostics:** Exact 256-pt Gauss–Legendre `DSR_BLdP` (Lo 2002 / Bailey & López de Prado 2014), exact correlated-Gaussian null `DSR_corr` (`compute_correlated_null_dsr`), joint one-sided Romano–Wolf stepdown (`Joint p_RW`), and Meucci (2009) participation-ratio `N_eff` (`1.03` on `c299`, `1.02` on `OOD 5.3C-1`).
- **Track 06 Extension Verdicts:** `T3` (`MSGCASurpriseFusion`) + `Static EWMA(0.90)` is a **`STRONG INCLUDE`**; unbiased log-symmetric `T2` (`δ₀ = 0.25`, `b ∈ {0.50, 0.0}`) serves as an honest falsification of jump-reset complexity (`b050 < b000 < static_ewma090`); `T4` is a compact appendix ablation; `T1` (`Downside-ES` standalone) is an honest falsification.

---

## Zero-Shot OOD Stress Test (`OOD 5.3C-1`, `K = 65`) & `PIT-300` Counterfactual

Full **3-seed `OOD 5.3C-1`** (`64` Stage 2 runs over Buckets A distressed/Ch.11 with Shumway `-30%/-55%` haircuts, B M&A buyouts `0%`, and C unseen mid-cap survivors; `T+1 + rf_daily`, `5 bps`, pool `M = 24`, `N_eff = 1.02`):

| Strategy (`OOD 5.3C-1`, `K = 65`) | Seeds | `Port-3` SR5 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `Joint p_RW` (`P4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1/N` (`equal_weight_1_n`)** | — | `-0.2484` | `0.0302` | `46.96%` | — | — | — |
| **`LW-Cap` benchmark** | — | `+0.1304` | `0.0444` | `27.72%` | — | — | — |
| **`TimeMixer + MSGCA` (`EWMA 0.90`)** | 3 | `-0.0020` | `0.0683` | `26.38%` | **`+0.1321`** | `17.21%` | `0.6705` |
| **`T3: MSGCA-Surprise` (`EWMA 0.90`)** | 3 | **`+0.0214`** | `0.0716` | `25.41%` | `+0.1271` | **`16.96%`** | `0.6747` |
| **`PatchTST` (no news, `EWMA 0.90`)** | 3 | `+0.0123` | `0.0682` | `25.61%` | `+0.1309` | `17.27%` | `0.6705` |
| **`T4: Contagion + MSGCA` (`EWMA 0.90`)** | 3 | `+0.0099` | `0.0718` | `25.84%` | `+0.1149` | `17.35%` | `0.6905` |
| **`PatchTST + MSGCA` (`EWMA 0.90`)** | 3 | `+0.0092` | `0.0729` | `26.40%` | `+0.1291` | `17.57%` | `0.6723` |
| **`GARCH-X` (frozen, `EWMA 0.90`)** | 1 | `+0.0617` | `0.0550` | `26.06%` | `+0.1023` | `18.41%` | `0.7029` |

`TimeMixer + MSGCA + Static EWMA(0.90)` reaches `Port-4 SR5 = +0.1321` (`MDD 17.21%`, beating `LW-Cap +0.1304`), while `T3 + Static EWMA(0.90)` achieves the `#1` neural `Port-3 SR5 = +0.0214` and `#1` lowest `Port-4 MDD = 16.96%` across all strategies.

**`PIT-300` Counterfactual Disclosure (1-seed `s42`):** `survivor_mean_loss = 0.023055`, `point_in_time_masked_mean_loss = 0.023046`, **`abs_delta = 8.94e-6` (`-0.039%`)**. Because `81/82` excluded Fold-1 non-survivor tickers terminate in FNSPID by `2020-07-02`, this 1-seed check is effectively driven by a single ticker (`VMW`).

---

## Verification & Reproduction CLI

Requires [`uv`](https://docs.astral.sh/uv/) and Python `>= 3.11`:

```bash
# Install dependencies and run local verification gates (no FNSPID or GPU needed)
uv sync
uv run ruff check . | head -n 60
uv run mypy src/ | head -n 60
timeout 120 uv run pytest -o "markers=smoke" -m smoke -q --tb=short

# Compare Stage 1 OOS and Stage 2 portfolio reports
uv run scripts/compare_runs.py --oos-report "artifacts/runs/stage1_oos_*/oos_report.json"
uv run scripts/compare_runs.py --stage2-report "artifacts/runs/stage2_*/stage2_report.json"
```

Typical pipeline entrypoints (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [AGENTS.md](AGENTS.md) for full options):

```bash
# Stage 1: build panel/FinBERT caches, train neural model, run econometric baselines, stitch OOS
uv run python scripts/prepare_stage1_cache.py --ticker-set paper_clean_300 --folds 1 2 3
uv run python -m src.training.train model=patchtst_s416_msgca data=fnspid_stage1_clean300_ewma_full data.fold=3 train.seed=42
uv run python scripts/run_stage1_econometric.py --model garch_x --fit-mode rolling --ticker-set paper_clean_300 --lookback 60 --fold 3
uv run python scripts/run_stage1_oos_eval.py --run-id stage1_oos_eval --calibration-mode asymmetric_cqr_aci --score-scale-mode sigma

# Stage 2: run Woodbury conformal SOCP walk-forward backtest (e.g. Static EWMA(0.90), T+1 + rf_daily)
uv run python scripts/run_stage2_socp.py --help
```

---

## Repository Layout

```text
DecisionForecast/
├── configs/        # Hydra configs (config.yaml, data/, model/, train/default.yaml)
├── docs/           # ARCHITECTURE.md, STATE.md, NEXT_STEP.md, adr/ (ADR-000..025), plans/, report/
├── paper/          # Manuscripts (vak_k1_ru/, diplom_v3_ru/), figures, extraction/plotting scripts (scripts/)
├── scripts/        # Cache, Stage 1/2 runners, OOD inference, compare_runs.py, Colab/RunPod sync helpers
├── src/
│   ├── data/       # Walk-forward splits, Selective RevIN, FinBERT MIL text bags, panel caches
│   ├── stage1/     # Modular contracts, fusions (incl. T3), contagion (T4), heads, registry
│   ├── models/     # PatchTST, TimeMixer, TimeXer, iTransformer, DLinear, MIL, econometric baselines
│   ├── evaluation/ # Pooled ewma_shared CQR+ACI, CRPS/wQL/FZ0/Winkler, DM/CW/MCS, OOS stitching
│   ├── stage2/     # Conformal sets, covariance/EWMA/T1/T2, Woodbury SOCP solver, LoRA, backtest
│   ├── training/   # Hydra Stage 1 training pipeline and econometric runner
│   └── utils/      # Atomic I/O, seeding, device, logging
├── tests/          # Synthetic unit & smoke tests (Stage 1, Stage 2, Track 06, v2.4.2 R0 suites)
├── pyproject.toml
└── uv.lock
```
