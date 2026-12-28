# DecisionForecast

**English** | [Русский](README.ru.md)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.13+](https://img.shields.io/badge/PyTorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hydra + uv](https://img.shields.io/badge/Config-Hydra%20%7C%20uv-89B4FA)](pyproject.toml)
[![Smoke tests: 153](https://img.shields.io/badge/smoke%20tests-153%20collected-2EA44F)](tests/)

**DecisionForecast** is a causal two-stage research framework for multimodal probabilistic equity forecasting and conformal second-order cone portfolio optimization (SOCP) on the FNSPID benchmark (`N = 299` survivor-conditioned US equities, ADRs, and REITs excluding the bond ETF `BSV`; lookback `L = 60`, horizons `H = 10`, left-skewed quantile grid `Q = 15` over `0.005..0.99`, walk-forward test period `2021–2023`).

---

## Problem Statement & Architecture

Standard financial risk pipelines evaluate marginal forecast accuracy in isolation from downstream portfolio turnover, cross-asset dependence, and execution frictions. DecisionForecast decouples distributional modeling (Stage 1) from decision-level uncertainty quantification and allocation (Stage 2) while preventing double-conformalization: **raw Stage 1 quantiles feed Stage 2 directly**, whereas Stage 1 asymmetric CQR+ACI calibration is evaluated independently for marginal forecasting quality.

```mermaid
flowchart LR
    A["FNSPID Panel<br/>(N=299, L=60, 2015-2023)"] --> B["Stage 1 Forecaster<br/>(Selective RevIN + FinBERT MIL<br/>+ DirectIQF Student-t)"]
    B -->|"Raw quantiles (H=10, Q=15)<br/>Zero double-conformalization"| C["Stage 2 Static EWMA(0.90)<br/>+ K=10 Factor Woodbury<br/>Conformal SOCP"]
    C --> D["T+1 Close Execution<br/>+ Daily 3M T-Bill rf_daily<br/>(5 / 10 bps costs)"]
    B -.->|"Separate marginal audit"| E["Asymmetric CQR+ACI<br/>(ewma_shared, lambda=0.75)<br/>CRPS / wQL / FZ0 / DQ / Z2"]
```

- **Stage 1 (`src/stage1/`, `src/models/`):** Causal walk-forward splits (`purge = 9`, `embargo = 14`), `Selective RevIN` with `EWMA(span = 20)` scaling on endogenous channels only, `FinBERT` (Araci, 2019) MIL daily headline bags (`Set Transformer` / `Gated MIL` / `Mean`) with cosine deduplication and `OGM-GE` balancing, `DirectIQF` Student-*t* monotone quantile head with causal `HAR-v2` scale dynamics, and equal-info econometric and tabular baselines.
- **Stage 2 (`src/stage2/`):** Model-agnostic low-rank Woodbury `K`-factor (`n_factors = 10`) Conformal SOCP with institutional capped-simplex weights (`w_max = 0.05`), 1D projected portfolio conformal calibration (`Leverage Dial`), `Static EWMA(0.90)` scale smoothing, continuous `752`-day December mark-to-market (`2021–2023`), `T+1` close execution with daily 3M T-bill rates, and joint Romano–Wolf / Deflated Sharpe inference (`n_boot = 5000`, `block_len = 10`).

---

## Key Empirical Findings & Methodological Disclosures

- **Stage 1 to Stage 2 Non-Monotonicity:** Marginal distributional ranking does not linearly predict downstream portfolio Sharpe. On `N = 299`, `PatchTST + MSGCA` leads Stage 1 proper scores (`CalCRPS = 0.02478`, `CalFZ0 (h=1) = -3.1042`, sole `h=1` `FZ0` MCS survivor across `3/3` matched seeds), yet `TimeXer + MSGCA` (`+0.2246` unsmoothed, first neural model to beat `LW-Cap` `+0.2211` out of the box) and `TimeMixer + MSGCA` (`+0.2017` unsmoothed) achieve stronger Stage 2 Sharpe ratios. Similarly, causal news-surprise fusion (`MSGCA-Surprise`) slightly softens Stage 1 `CalCRPS` (`+0.00004`) while improving Stage 2 Sharpe on both universes through lower day-to-day forecast jitter.
- **`Static EWMA(0.90)` Turnover Control:** One-parameter causal smoothing of conditional risk scales (`λ = 0.90`) reduces one-way portfolio turnover by **`-43%` to `-56%`** across every tested model family (`-44.6%` to `-55.7%` on `N = 299`; `-42.8%` to `-53.7%` on `K = 65`), outperforming unsmoothed runs on `6/6` families on both universes.
- **Zero-Shot Distress & Delisting Stress Test (`K = 65`):** On an unseen universe combining distressed/Chapter 11 equities with Shumway (1997) delisting haircuts (`-30%` / `-55%`), M&A buyouts (`0%`), and unseen mid-cap survivors, `1/N` drops to `-0.2484` (`MDD 46.96%`). With `Static EWMA(0.90)`, `TimeMixer + MSGCA` reaches `Port-4 SR5 = +0.1321` (exceeding `LW-Cap` `+0.1304`), while `PatchTST + MSGCA-Surprise` achieves the top neural `Port-3 SR5 = +0.0214` and lowest `Port-4 MDD = 16.96%`.
- **Survivorship Check (`PIT-300`):** A 1-seed (`s42`) point-in-time counterfactual masking non-survivor tickers yields `survivor_mean_loss = 0.023055` vs. `point_in_time_masked_mean_loss = 0.023046` (`abs_delta = 8.94e-06`, **`-0.039%`**). Because `81/82` excluded Fold-1 non-survivor tickers terminate in FNSPID by `2020-07-02`, this check is effectively driven by a single ticker (`VMW`) and is reported as a bounded diagnostic rather than a full survivorship-free guarantee.
- **Honest Negative Results (`Val-1` LoRA, `Downside-ES`, Jump-Gated EWMA):**
  - *Fisher-consistent `Val-1` LoRA (`λ_real = 0.25`):* Architecture-sensitive and non-universal — shifts `PatchTST + MSGCA` from `+0.1046` to `+0.1761` (`p_2s = 0.1300`), lowers `TimeMixer + MSGCA` from `+0.2017` to `+0.1031` (`p_2s = 0.0870`), and is null on `PatchTST` without news (`p_2s = 0.6341`) and `GARCH-X` (`p_2s = 0.5001`).
  - *`Downside-ES` risk scale (1-seed `s42`):* Neutral on `N = 299` (`+0.1472 -> +0.1498`, `TO +1.8%`) and worse on `K = 65` (`-0.1880 -> -0.2136`), indicating higher finite-sample estimation variance in extreme left-tail quantiles (`τ ≤ 0.05`) relative to the central 90% spread.
  - *Adaptive jump-gated EWMA (`δ_0 = 0.25`):* Adding jump-triggered memory resets underperforms constant `Static EWMA(0.90)` across all tested neural families on `K = 65` and on `SR10`/`TO` across `6/6` families on `N = 299`.
- **News Timestamp Boundary & Multi-Horizon Test Power:** FNSPID stores date-only news timestamps at `00:00:00 UTC` (see [ADR-014](docs/adr/ADR-014-pure-equity-universe-hawkes-carryover-and-multiscale-moe.md)). Both a 5-seed zero-retrain `D-1` inference shift (`0.02479`) and a 3-seed native `D-1` retrain (`0.02480`) confirm minimal CRPS sensitivity. Across Stage 1 models, `Z2 NonOv (h=10)` attains `100.0%` for `12/12` models because non-overlapping stride-10 Acerbi & Székely (2014) + Hommel (1983) subsampling leaves low finite-sample power (`n_sub ≈ 72`, harmonic factor `H_10 = 2.929`).

---

## Glossary & Empirical Results

### Strategy & Metric Glossary

| Term | Definition |
| :--- | :--- |
| **`Port-3`** | Fully invested (`leverage = 1.0`) capped-simplex (`w_max = 0.05`) Conformal SOCP portfolio using 1D projected calibration (`h = 10`, `K = 10` factors). |
| **`Port-4`** | `Port-3` augmented with a multi-horizon trajectory funnel and the causal conformal `Leverage Dial` allocating defensive weight into daily 3M T-bills. |
| **`LW-Cap`** | Ledoit–Wolf shrinkage minimum-variance benchmark with the same `w_max = 0.05` upper weight cap and rebalance schedule. |
| **`SR5` / `SR10`** | Annualized net excess Sharpe ratio over daily 3M T-bill rates at `5 bps` and `10 bps` one-way transaction costs. |
| **`TO`** | Mean one-way portfolio turnover per rebalance event (`0.5 * sum |w_new - w_drifted|`). |
| **`MDD`** | Maximum peak-to-trough drawdown over the continuous `752`-day out-of-sample equity curve. |
| **`DSR_BLdP`** | Deflated Sharpe Ratio (Lo, 2002; Bailey & López de Prado, 2014) using exact 256-point Gauss–Legendre `E[max Z]` scaled by cross-family Sharpe dispersion `s_cross`. |
| **`DSR_corr`** | Correlated-Gaussian null Deflated Sharpe Ratio using exact Monte Carlo `E[max G]` for `G ~ N(0, C_M)` over the pool return-correlation matrix `C_M`. |
| **`Joint p_RW`** | One-sided Romano–Wolf stepdown *p*-value testing simultaneous outperformance across all `M` ensemble strategies against matched `LW-Cap` (`n_boot = 5000`, `block_len = 10`). |

### Table 1: Stage 1 Probabilistic Forecasting (`N = 299`, `725` OOS days, `2021–2023`)

Evaluation protocol: `--exclude-tickers BSV`, pooled asymmetric `ewma_shared` CQR+ACI (`γ = 0.005`, `λ_pool = 0.75`), Hommel combination (`mc_samples = 2500`). Econometric baselines are 1-seed deterministic fits; `LightGBM-QR` is 1-seed stochastic.

| Model | Seeds | Raw CRPS | Cal CRPS | Cal wQL | Cal FZ0 (`h=1`) | Coverage | `DQ` (`h=1`) | `Z2` Boot (`h=1`) | `Z2` NonOv (`h=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PatchTST + MSGCA` | 5 | `0.02477` | `0.02478` | `0.36628` | `-3.1042` | `90.31%` | `91.2%` | `99.7%` | `100.0%` |
| `TimeMixer + MSGCA` | 5 | `0.02479` | `0.02479` | `0.36651` | `-3.0983` | `90.31%` | `89.2%` | `99.5%` | `100.0%` |
| `PatchTST + MSGCA` (`D-1` shift) | 5 | `0.02479` | `0.02479` | `0.36668` | `-3.0989` | `90.30%` | `90.7%` | `99.8%` | `100.0%` |
| `PatchTST` (no news) | 5 | `0.02478` | `0.02480` | `0.36719` | `-3.0925` | `90.45%` | `90.8%` | `99.5%` | `100.0%` |
| `GARCH-X` (rolling, 3 folds) | 1 | `0.02481` | `0.02481` | `0.36645` | `-3.1009` | `90.28%` | `93.6%` | `99.3%` | `100.0%` |
| `AsymHAR-Skew-t` | 1 | `0.02478` | `0.02481` | `0.36820` | `-3.0806` | `90.17%` | `81.3%` | `100.0%` | `100.0%` |
| `GARCH-X` (frozen) | 1 | `0.02483` | `0.02483` | `0.36664` | `-3.1028` | `90.42%` | `93.0%` | `99.0%` | `100.0%` |
| `LightGBM-QR 400` (multimodal) | 1 | `0.02493` | `0.02492` | `0.37255` | `-3.0461` | `89.77%` | `55.2%` | `99.7%` | `100.0%` |
| `LightGBM-QR 400` (vol/macro) | 1 | `0.02495` | `0.02494` | `0.37308` | `-3.0440` | `89.71%` | `53.5%` | `99.7%` | `100.0%` |
| `GJR-GARCH` (frozen) | 1 | `0.02501` | `0.02503` | `0.38405` | `-3.0564` | `90.76%` | `89.3%` | `99.7%` | `100.0%` |
| `CAViaR-AS` | 1 | `0.02543` | `0.02541` | `0.37745` | `-3.0677` | `91.08%` | `88.0%` | `99.3%` | `100.0%` |
| `QR-Ridge` (`L=60`) | 1 | `0.02569` | `0.02559` | `0.38390` | `-3.0665` | `90.40%` | `60.2%` | `99.7%` | `100.0%` |

*Matched 3-seed extensions (`CalCRPS / CalWQL / CalFZ0 (h=1)` vs. canonical 3-seed `PatchTST + MSGCA` `0.02477 / 0.36605 / -3.1062`): native `D-1` `PatchTST + MSGCA` (`0.02480 / 0.36697 / -3.0927`), `TimeXer + MSGCA` (`0.02486 / 0.36837 / -3.0839`), `PatchTST + MSGCA-Surprise` (`0.02481 / 0.36749 / -3.0895`), and `PatchTST + Contagion + MSGCA` (`0.02481 / 0.36749 / -3.0915`).*

### Table 2: Stage 2 Conformal SOCP Portfolio Optimization (`N = 299`, `752` trading days)

Symmetric execution protocol: `T+1` close fill, daily 3M T-bill `rf_daily`, `rebalance_every = 5`, `n_factors = 10`, `n_boot = 5000`, `block_len = 10`. Cross-family pool `M = 20`, Meucci participation ratio `N_eff = 1.03`. Fixed-schedule baselines (`5 bps`): `1/N` = `+0.5123` (`MDD 20.45%`, `TO 0.0214`), `LW-Cap` = `+0.2211` (`MDD 14.88%`, `TO 0.0868`), `EWMA20 Risk Parity` = `+0.3278` (`MDD 19.19%`), `Hist MinCVaR Cap` = `+0.1864` (`MDD 22.38%`).

| Model / Smoothing Mode | Seeds | `LW-Cap` SR | `Port-3` SR5 | `Port-3` SR10 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `Joint p_RW` | `DSR_BLdP` | `DSR_corr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TimeXer + MSGCA` (unsmoothed) | 3 | `+0.2211` | `+0.2246` | `+0.1358` | `0.2250` | `18.97%` | `+0.2002` | `13.55%` | `0.7035` | `0.561` | `0.566` |
| `TimeXer + MSGCA` (`EWMA 0.90`) | 3 | `+0.2211` | `+0.2718` | `+0.2283` | `0.1119` | `17.35%` | `+0.2158` | `12.01%` | `0.6215` | `0.593` | `0.598` |
| `TimeMixer + MSGCA` (unsmoothed) | 5 | `+0.2211` | `+0.2017` | `+0.0998` | `0.2571` | `18.82%` | `+0.1908` | `14.12%` | `0.7379` | `0.546` | `0.551` |
| `TimeMixer + MSGCA` (`EWMA 0.90`) | 5 | `+0.2211` | `+0.2639` | `+0.2192` | `0.1146` | `17.69%` | `+0.2195` | `12.09%` | `0.6345` | `0.588` | `0.593` |
| `PatchTST + MSGCA` (unsmoothed) | 5 | `+0.2211` | `+0.1046` | `-0.0079` | `0.2808` | `18.96%` | `+0.0686` | `15.58%` | `0.8068` | `0.479` | `0.484` |
| `PatchTST + MSGCA` (`EWMA 0.90`) | 5 | `+0.2211` | `+0.2004` | `+0.1511` | `0.1259` | `17.57%` | `+0.1501` | `13.21%` | `0.7397` | `0.545` | `0.550` |
| `PatchTST + MSGCA` (native `D-1`, `EWMA 0.90`) | 3 | `+0.2211` | `+0.2124` | `+0.1633` | `0.1258` | `17.67%` | `+0.1698` | `13.06%` | `0.7215` | `0.553` | `0.558` |
| `PatchTST` (no news, unsmoothed) | 5 | `+0.2211` | `+0.1083` | `+0.0068` | `0.2563` | `19.88%` | `+0.1101` | `15.35%` | `0.8068` | `0.481` | `0.486` |
| `GARCH-X` (unsmoothed) | 1 | `+0.2211` | `+0.1661` | `+0.1024` | `0.1614` | `18.93%` | `+0.1534` | `12.33%` | `0.7950` | `0.521` | `0.526` |
| `GARCH-X` (`EWMA 0.90`) | 1 | `+0.2211` | `+0.2871` | `+0.2523` | `0.0894` | `16.19%` | `+0.2650` | `10.54%` | `0.5895` | `0.603` | `0.608` |
| `CAViaR-AS` (unsmoothed) | 1 | `+0.2211` | `+0.1363` | `+0.0403` | `0.2423` | `21.34%` | `+0.1790` | `13.42%` | `0.8068` | `0.500` | `0.506` |
| `AsymHAR-Skew-t` (unsmoothed) | 1 | `+0.2211` | `+0.1148` | `+0.0030` | `0.2832` | `18.76%` | `+0.0726` | `16.00%` | `0.8068` | `0.486` | `0.491` |
| `LightGBM-QR 400` (multimodal) | 1 | `+0.2211` | `+0.1029` | `+0.0001` | `0.2606` | `19.12%` | `+0.0543` | `15.41%` | `0.8068` | `0.477` | `0.483` |
| `TimeMixer + MSGCA` (`Nested Val-2`) | 5 | `+0.2292` | `+0.2619` | `+0.2130` | `0.1411` | `17.79%` | `+0.2631` | `12.10%` | `0.6455` | `0.587` | `0.592` |
| `PatchTST + MSGCA` (`Nested Val-2`) | 5 | `+0.2405` | `+0.2353` | `+0.1879` | `0.1359` | `17.57%` | `+0.1861` | `12.07%` | `0.7175` | `0.569` | `0.573` |
| `GARCH-X` (`Nested Val-2`) | 1 | `+0.2534` | `+0.3349` | `+0.3015` | `0.1035` | `16.19%` | `+0.3068` | `10.54%` | `0.5795` | `0.634` | `0.639` |

*In the separate 27-strategy comparison including news-surprise fusion ([ADR-025](docs/adr/ADR-025-track06-thesis-extensions.md)), matched 3-seed `PatchTST + MSGCA-Surprise` achieves `Port-3 SR5 = +0.1723` (unsmoothed) and `+0.2350` (`EWMA 0.90`), ahead of matched 3-seed `PatchTST + MSGCA` (`+0.1045` and `+0.2092`).*

### Table 3: Zero-Shot Distress & Delisting Stress Test (`K = 65`)

Three-seed zero-shot transfer from `N = 299` checkpoints onto `K = 65` unseen tickers (distressed/Chapter 11 with Shumway `-30%` / `-55%` haircuts, M&A buyouts `0%`, and unseen mid-cap survivors). Cross-family pool `M = 24`, Meucci `N_eff = 1.02`, `T+1` execution with daily 3M T-bill `rf_daily` and `5 bps` transaction costs.

| Strategy (`K = 65`, `EWMA 0.90` for conformal models) | Seeds | `Port-3` SR5 | `Port-3` TO | `Port-3` MDD | `Port-4` SR5 | `Port-4` MDD | `Joint p_RW` (`P4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1/N` (equal weight) | — | `-0.2484` | `0.0302` | `46.96%` | — | — | — |
| `LW-Cap` benchmark | — | `+0.1304` | `0.0444` | `27.72%` | — | — | — |
| `TimeMixer + MSGCA` (`EWMA 0.90`) | 3 | `-0.0020` | `0.0683` | `26.38%` | `+0.1321` | `17.21%` | `0.6705` |
| `PatchTST + MSGCA-Surprise` (`EWMA 0.90`) | 3 | `+0.0214` | `0.0716` | `25.41%` | `+0.1271` | `16.96%` | `0.6747` |
| `PatchTST` (no news, `EWMA 0.90`) | 3 | `+0.0123` | `0.0682` | `25.61%` | `+0.1309` | `17.27%` | `0.6705` |
| `PatchTST + Contagion + MSGCA` (`EWMA 0.90`) | 3 | `+0.0099` | `0.0718` | `25.84%` | `+0.1149` | `17.35%` | `0.6905` |
| `PatchTST + MSGCA` (`EWMA 0.90`) | 3 | `+0.0092` | `0.0729` | `26.40%` | `+0.1291` | `17.57%` | `0.6723` |
| `GARCH-X` (frozen, `EWMA 0.90`) | 1 | `+0.0617` | `0.0550` | `26.06%` | `+0.1023` | `18.41%` | `0.7029` |

*Without `Static EWMA(0.90)`, `Port-3 SR5` on `K = 65` spans `-0.1705` (`TimeMixer + MSGCA`) to `-0.0663` (`GARCH-X`); applying `EWMA(0.90)` cuts turnover by `-42.8%` to `-53.7%` and raises every model monotonically. Full four-mode sensitivity tables are in [ADR-025](docs/adr/ADR-025-track06-thesis-extensions.md).*

---

## Quickstart CLI

Requires [`uv`](https://docs.astral.sh/uv/) and Python `>= 3.11`.

### 1. CPU Smoke Verification (no dataset required)

```bash
uv sync
uv run ruff check .
uv run mypy src/
timeout 120 uv run pytest -o "markers=smoke" -m smoke -q --tb=short
uv run python -m src.training.cli backbone=patchtst fusion=msgca data=c300 train.dry_run=true
uv run python scripts/run_stage2_socp.py --synthetic-smoke --run-id stage2_smoke
```

### 2. Full FNSPID Reproduction

```bash
# Download FNSPID and build fold-isolated panel/FinBERT caches
uv run python scripts/download_fnspid.py --out-dir Data/FNSPID
uv run python scripts/prepare_stage1_cache.py --ticker-set paper_clean_300 --folds 1 2 3

# Train Stage 1 neural forecaster (repeat for folds 1, 2, 3 and seeds as needed)
uv run python -m src.training.cli backbone=patchtst fusion=msgca data=c300 data.fold=3 train.seed=42

# Run econometric baseline
uv run python scripts/run_stage1_econometric.py --model garch_x --fit-mode rolling --ticker-set paper_clean_300 --lookback 60 --fold 3

# Stitch Stage 1 OOS evaluation with locked calibration parameters
uv run python scripts/run_stage1_oos_eval.py \
  --run-id stage1_oos_eval \
  --model-spec "patchtst_msgca=DIR_F1,DIR_F2,DIR_F3" \
  --calibration-mode asymmetric_cqr_aci \
  --score-scale-mode sigma \
  --unified-cal-scale ewma_shared \
  --pool-shrink-lambda 0.75 \
  --gamma 0.005 \
  --combination-mode hommel \
  --mc-samples 2500 \
  --exclude-tickers BSV \
  --no-pareto-tail \
  --data-root Data/FNSPID \
  --ticker-set paper_clean_300

# Run Stage 2 Woodbury Conformal SOCP with Static EWMA(0.90) and T+1 execution
uv run python scripts/run_stage2_socp.py \
  --fold-dirs DIR_F1 DIR_F2 DIR_F3 \
  --run-id stage2_ewma090 \
  --rebalance-every 5 \
  --n-factors 10 \
  --scale-ewma-lambda 0.90 \
  --execution-lag-bars 1 \
  --use-default-tbill-rf \
  --include-trailing-mtm \
  --universe-json Data/FNSPID/cache/paper_clean_300_universe.json \
  --exclude-tickers BSV

# Compare Stage 1 and Stage 2 reports
uv run scripts/compare_runs.py --oos-report "artifacts/runs/stage1_oos_*/oos_report.json"
uv run scripts/compare_runs.py --stage2-report "artifacts/runs/stage2_*/stage2_report.json"
```

---

## Repository Structure

```text
DecisionForecast/
├── configs/               # Hydra configs (config.yaml, backbone/, fusion/, aggregator/, data/, model/, stage2/, train/)
├── docs/
│   └── adr/               # Architectural Decision Records (ADR-002..ADR-025)
├── paper/
│   ├── diplom_v3_ru/      # MSc thesis manuscript (Диплом_v3.md), chapters, evidence pack, figures
│   ├── vak_k1_ru/         # Journal manuscript (Статья_ВАК_К1.md) and figures
│   └── scripts/           # Aggregation, parity verification, plotting, and bibliography scripts
├── scripts/               # Dataset download, cache builder, Stage 1/2 runners, OOD & comparison CLIs
├── src/
│   ├── data/              # Walk-forward splits, Selective RevIN, MIL text bags, panel caches
│   ├── evaluation/        # Asymmetric CQR+ACI, CRPS/wQL/FZ0/Winkler, DM/CW/MCS, OOS stitching
│   ├── features/          # Technical indicators and orthogonal basis features
│   ├── models/            # Backbones (PatchTST, TimeMixer, TimeXer, iTransformer, DLinear), MIL, baselines
│   ├── stage1/            # Modular contracts, forecaster, fusions, contagion block, heads, registry
│   ├── stage2/            # Conformal sets, covariance/EWMA, Woodbury SOCP solver, LoRA adapter, backtest
│   ├── training/          # Stage 1 Hydra CLI, builder, engine, evaluator, econometric runner
│   └── utils/             # Device selection, seeding, run summaries, MLflow helpers
├── tests/                 # Unit and smoke tests (Stage 1, Stage 2 SOCP, anti-leakage, calibration, parity)
├── pyproject.toml
├── uv.lock
├── README.md
└── README.ru.md
```

---

## Technical ADRs, Manuscripts & Citation

- **Core ADRs:**
  - [ADR-014 — Pure US-Equity Universe & Midnight-UTC Hawkes Carryover](docs/adr/ADR-014-pure-equity-universe-hawkes-carryover-and-multiscale-moe.md)
  - [ADR-023 — Stage 2 Conformal Ellipsoidal SOCP & Detached-Radius LoRA](docs/adr/ADR-023-stage2-conformal-ellipsoidal-socp-and-detached-lora.md)
  - [ADR-024 — Unified Remediation, Symmetric Stage 2 Matrix & OOD Stress Tests](docs/adr/ADR-024-v24-unified-remediation-and-ood-stress.md)
  - [ADR-025 — Thesis Extensions & `Static EWMA(0.90)` Head-to-Head Evaluation](docs/adr/ADR-025-track06-thesis-extensions.md)
- **Manuscripts (Russian):**
  - Journal article: [paper/vak_k1_ru/Статья_ВАК_К1.md](paper/vak_k1_ru/Статья_ВАК_К1.md)
  - Thesis manuscript: [paper/diplom_v3_ru/Диплом_v3.md](paper/diplom_v3_ru/Диплом_v3.md)

### Citation

```bibtex
@misc{decisionforecast2026,
  title  = {DecisionForecast: Causal Multimodal Probabilistic Equity Forecasting and Conformal SOCP Portfolio Optimization},
  year   = {2026},
  note   = {Research repository accompanying the journal manuscript and MSc thesis; benchmarked on FNSPID (Dong et al., KDD 2024)},
  url    = {https://github.com/finch-the-birb/DecisionForecast}
}
```
