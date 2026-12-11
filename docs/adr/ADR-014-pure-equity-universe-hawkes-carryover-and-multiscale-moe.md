# ADR-014: Pure US-Equity `paper_clean` Universe, Midnight-UTC Hawkes Carryover Signaling, Direct-Head Convergence Fix, and Shared-Backbone Multi-Scale Regime-Routed MoE

- **Date:** 2026-12-07
- **Status:** Accepted
- **Sprint:** Sprint 4.13 (Pure-Equity Universe, Hawkes Carryover & Multi-Scale Regime-Routed MoE)

## Context
Empirical audit of the Sprint 4.12 Stage 1 run (`d14a1de`) exposed three methodological/optimization defects alongside a clear short- vs long-memory volatility trade-off across `L ∈ {20, 60, 120}`:
1. **31% non-equity ETF/ETN contamination in `paper_clean`:** Selecting top-100 liquid FNSPID CSVs admitted `31/100` ETFs/ETNs/bond/commodity/leveraged/volatility funds (`QQQ, VOO, VTI, EEM, EFA, FXI, EWZ, EWJ, VWO, XLF, XLE, XLK, XLV, XLI, XLP, XLU, XLY, XOP, XBI, IBB, GDX, VNQ, TLT, AGG, LQD, JNK, GLD, USO, TQQQ, UVXY, VXX`), injecting multi-asset index collinearity and invalidating Stage 2 single-stock SOCP portfolio construction.
2. **Dead `beta_offhours` and `400x`-attenuated `alpha_age` on daily `00:00 UTC` FNSPID news:** Because `nasdaq_exteral_data` stores date-level timestamps at `00:00:00 UTC` (`19:00/20:00 ET`), `is_offhours == 1.0` held on `100%` of `408,185` slots (making `+ beta_offhours * 1.0` softmax shift-invariant with $\partial \mathcal{L}/\partial \beta_{\text{off}} \equiv 0$), while `alpha_age` initialized at `-6.0` ($\sigma(-6.0) \approx 0.00247$) froze `text_hawkes_alpha ≈ 0.00248`.
3. **`epochs=20` under-convergence on calibrated direct linear heads (`timexer_m1_1_scalehead*`):** Decoupling `lr=0.0002` and `head_lr_mult=0.1` eliminated step-0 instability under `crps_norm`, but `20` epochs left unanchored direct heads still improving at final epoch.
4. **Regime-dependent volatility lookback (`L=20` crisis agility vs `L=120` calm-regime persistence):** Single-lookback backbones force a static compromise between rapid regime adaptation (`L=20`, `[FinTSB_2025.pdf | p. 7]`) and half-year GARCH persistence (`L=120`, `[Zhao_2024_GARCH_NN_Volatility.pdf | p. 6]`).

## Decision
Implemented four strictly file-isolated DAG tasks across two waves on `feat/phase2-timexer`:

1. **Pure Single-Name US-Equity `paper_clean` Universe (`t1-equity-universe`, `src/data/stage1_cache.py`, `scripts/prepare_stage1_cache.py`, `configs/data/fnspid_stage1.yaml`):**
   - Added deterministic offline `NON_EQUITY_ETF_ETN_TICKERS: frozenset[str]` (`704` uppercase symbols covering all `31` contaminated Sprint 4.12 symbols plus broad, sector, international, bond, commodity, currency, REIT-index, leveraged/inverse, volatility/VIX, and crypto ETFs/ETNs), `exclude_non_equity: bool = True`, and `allowed_tickers: Sequence[str] | None = None` in `select_clean_liquid_universe()`.
   - Recorded `"selection_protocol": "survivor_conditioned_panel_causal_liquidity_rank"`, `"exclude_non_equity"`, and `"n_excluded_non_equity"` in `paper_clean_universe.json`, explicitly documenting `2015–2023` survivor-conditioned balanced-panel continuity vs strictly causal Fold-1 Train (`<= 2019-12-31`) median dollar-volume ranking, and wired `clean_exclude_non_equity: true` + `--exclude-non-equity / --no-exclude-non-equity`.

2. **Midnight-UTC Hawkes Carryover & Centered Off-Hours Contrast (`t2-hawkes-carryover`, `src/models/text_mil.py`, `src/data/news_binding.py`):**
   - Updated `GatedAttentionMILTextEncoder` with `alpha_age_init: float = -1.5` ($\text{softplus}(-1.5) \approx 0.2014$, $\sigma(-1.5) \approx 0.182$ — `74x` stronger initial gradient), causal multi-day/weekend carryover indicator $c_{t,j} = \mathbb{1}(\Delta t_{t,j} > 24.0\text{ h})$ weighted by learnable `beta_carryover` (breaking softmax shift-invariance on Monday/post-holiday `00:00 UTC` bags without changing `.npz` cache schema), masked-bag-centered $\tilde{o}_{t,j} = o_{t,j} - \bar{o}_t$, and `get_text_diagnostics()`.
   - Updated `pack_daily_news_bags(..., stratified_recency=True)` to stratify by `age_hours <= 24.0` vs `> 24.0` with cross-pool recency backfill whenever `intra_pool` is empty (`is_offhours == 1.0` across all session items), protecting Monday `~20h` news from `44h–92h` weekend floods.

3. **Shared-Backbone Multi-Scale Regime-Routed MoE for Residual & Direct Heads (`t3-multiscale-moe`, `src/models/timexer_qr.py`, `configs/model/timexer_qr_lowrank_ms.yaml`, `configs/model/timexer_qr_m1_1_ms.yaml`):**
   - Implemented `TimeXerQR._encode_multiscale_summaries`: computes `v_exo` and `v_txt` once on full `L=120` context (`[TimeXer.pdf | p. 8]`), slices strictly causal trailing endogenous windows `x_m = x_endo[:, -L_m:, :]` (`L_m ∈ (20, 60, 120)` -> `N_{p,m} ∈ (3, 11, 23)` at `P=10, S=5`) with trailing `pos_emb[:, -n_p_m:, :]` and per-scale `reg_m = _resolve_regime_stats(x_m, ...)` + `destat_delta[:, :, -(n_p_m+1):]`, enforcing exact $\partial \mathbf{h}^{(20)}/\partial \mathbf{x}^{\text{endo}}_{0:100} \equiv \mathbf{0}$.
   - Added `MultiScaleLowRankMoEHead` (`head_type="multiscale_lowrank_resmoe"`) and `MultiScaleDirectLinearHead` (`head_type="multiscale_linear"`) sharing the identical `_MultiScaleRegimeRouter` ($\boldsymbol{\pi} \in \Delta^M$ with elementwise `router_scale_reg`/`router_scale_har`, no cross-feature `LayerNorm`) and Switch load-balancing penalty $\lambda_{\text{lb}} M \sum_{m=1}^M \bar{\pi}_m^2$ (`lambda_lb=0.01`), plus `B=1`-safe `pi_mean_scale_<L_m>` / `pi_std_scale_<L_m>` diagnostics.

4. **Training Pipeline & 11-Spec Stage 1 Matrix Integration (`t4-train-matrix-s413`, `src/training/train.py`, `scripts/run_stage1_matrix.py`):**
   - Wired `timexer_qr_lowrank_ms` & `timexer_qr_m1_1_ms`, smart Epoch-0 guard (`True` for `multiscale_lowrank_resmoe`, `False` for `multiscale_linear`), `compute_aux_loss` / `_clear_timexer_aux_cache`, decoupled `head_lr_mult` under `crps_norm`, and `get_text_diagnostics()` + `pi_mean_scale_*` telemetry into `summary.json`.
   - Registered `11` new `suite="ablations"` specs (`48` ablations total, keeping all earlier specs untouched): direct-head convergence (`timexer_m1_1_scalehead_L20_e30`, `timexer_m1_1_scalehead_har_e30`, `timexer_m1_1_scalehead_ms`, `timexer_m1_1_scalehead_ms_har` at `epochs=30, lr=0.0003, head_lr_mult=0.25`), multi-scale residual (`timexer_m1_lowrank_ms_no_har`, `timexer_m1_lowrank_ms_recency252`), `L=20` shrinkage mini-grid (`timexer_m1_lowrank_L20_a10`, `timexer_m1_lowrank_L20_a50`), and `M3` Hawkes-carryover (`timexer_m3_lowrank_L20_hawkes`, `timexer_m3_lowrank_L20_no_decay`, `timexer_m3_lowrank_ms_hawkes` at `text_lr_mult=1.0`).

## Grounding
- `[models/TSmodels/TimeMixer.pdf | pp. 3, 5 | Eq. (6)]`: Multi-scale future multipredictor mixing.
- `[models/TSmodels/TimeXer.pdf | pp. 2, 4-6, 8 | Eqs. (2)-(8)]`: Mismatched endogenous/exogenous lookback cross-attention (`L_endo <= L_exo`).
- `[models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | pp. 3-4 | Eqs. (3)-(6)]`: Soft regime-routed residual MoE without non-stationary expert contamination.
- `[models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | pp. 8, 10]` & `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]`: Non-crossing quantile increment dynamics.
- `[models/multimodal/Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)]`, `[models/multimodal/Ilse_2018_Attention_MIL.pdf | p. 4 | Eq. (9)]`, `[models/multimodal/Xu_2018_ACL_StockNet.pdf | pp. 3-4]`: Temporal Hawkes decay and gated MIL news aggregation.
- `[models/algo_traiding/FinTSB_2025.pdf | p. 7]` & `[models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | p. 6]`: `L=20` short-memory vs `L=120/126` half-year volatility horizons.

## Rejected Alternatives
- **Instantiating 3 separate `TimeXer` backbones for `(20, 60, 120)`:** Rejected to avoid `3x` encoder parameter bloat and overfitting; sharing `patch_proj`, encoder blocks, and full-length `v_exo`/`v_txt` across causal nested slices isolates receptive fields at `< 15%` parameter overhead.
- **Rebuilding `.npz` text-bag schema with new binary columns for weekend carryover:** Rejected because $c_{t,j} = \mathbb{1}(\Delta t_{t,j} > 24\text{ h})$ is an exact deterministic function of existing causal `bag_age_hours`.

## Verification Results
- `ruff` (all 12 Sprint 4.13 touched `.py` files): `All checks passed!` (`0` errors)
- `mypy` (all 7 Sprint 4.13 touched `src/` & `scripts/` files): `Success: no issues found in 7 source files`
- `full-pytest`: `timeout 240 uv run pytest -q --tb=short` -> **`434 passed, 85 warnings in 153.69s`** (`+26` new Sprint 4.13 tests, `0` failed)
- `forbidden-diff`: `git diff d14a1de..2dbfa7c -- configs/model/timexer_qr.yaml configs/model/timexer_qr_lowrank.yaml configs/model/timexer_qr_m1_1.yaml pyproject.toml uv.lock` -> empty.

## Consequences
- Runpod execution must rebuild `paper_clean` with `--exclude-non-equity --overwrite` (replacing Sprint 4.12's ETF-contaminated `paper_clean_universe.json` and `paper_clean_fold*.npz` caches with `100` pure single-name US equities), then execute the Sprint 4.13 1-seed (`seed=42`, Folds `1–3`) fast gate before promoting winners to the 5-seed Stage 1 matrix.
