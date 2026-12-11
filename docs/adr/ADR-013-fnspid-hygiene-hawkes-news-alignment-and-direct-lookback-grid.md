# ADR-013: FNSPID Universe & News Hygiene, Hawkes-Decay Weekend News Alignment, Rolling GJR Stability, and Direct-vs-Residual Lookback Grid

- **Date:** 2026-12-06
- **Status:** Accepted
- **Sprint:** Sprint 4.12 (FNSPID Hygiene, Hawkes MIL, Rolling GJR Guard & Direct/Lookback Parity)

## Context
Stage 1 empirical audits across Sprints 4.9–4.11 uncovered five concrete bottlenecks preventing clean neural-vs-econometric and multimodal (`M3` vs `M1`) inference:
1. **Rolling `GJRGARCHSkewTBaseline` numerical blow-ups:** `GJRGARCHSkewTBaseline.fit_predict()` checked only `np.isfinite(q_hat)`, allowing near-integrated or invalid MLE fits (`alpha + 0.5*gamma + beta >= 0.999`, `eta <= 2.1`, or `sigma_cum` explosion) to emit `raw_fz0 = 1e5+` outliers on single rolling windows.
2. **FNSPID price-universe survivorship/delisting attrition & news noise (`fnspid.pdf`, pp. 2, 5):** Only `48/61` tickers in `tickers.paper` remained tradable in Test (`2021–2023`), while raw FNSPID news contains ~`5.10%` Russian `Lenta.ru` articles (`800,974` items), `62.46%` rows with missing `Stock_symbol`, corporate ticker renames (`FB -> META`, `GOOGL/GOOG`), and syndicated wire-flood duplicates.
3. **Blind FIFO bag truncation & weekend/off-hours news-age blindness:** Arrival-order FIFO truncation at `M_max = 8` allowed Friday/weekend wire reprints in `(Close(t-1), Close(t)]` to evict breaking Monday intraday news, while standard `GatedAttentionMILTextEncoder` treated 68-hour-old Friday post-close items identically to 30-minute-old Monday 15:30 ET items.
4. **Direct-head `timexer_m1_1` gradient-scale handicap:** Under `ScaleNormalizedTrapezoidalCRPSLoss` (`crps_norm`), dividing `(y - q_hat)` by `sigma_scale ≈ base_scale` cancels the `base_scale` multiplier in `q_hat = h*mu + base_scale*q_tilde`, amplifying `dL/dq_tilde` ~`40x–60x` (`step-0 grad_norm ≈ 0.78` vs `0.011` under `quantile_huber` in `timexer_m1`) while `timexer_qr_m1_1.yaml` disabled `use_horizon_scale_head: false`.
5. **Untested volatility memory scale (`L`) & walk-forward crisis shifts (`2021 -> 2022`):** Both direct linear and low-rank residual heads were evaluated only at `L=60`/`L=96`, without a weekly-aligned lookback grid `L ∈ {20, 60, 120}` or causal training-recency / Val-1 checkpoint averaging ablations.

## Decision
Implemented five strictly file-isolated DAG tasks across two waves on `feat/phase2-timexer` (plus a verifier-caught consumer patch for `ticker_set="paper_clean"`):

1. **Rolling GJR-GARCH Skew-t Parameter & Forecast Guards (`t1-gjr-guard`, `src/models/baselines_econometric.py`, `tests/test_sprint412_gjr_rolling_guard_smoke.py`):**
   - Added strict return-scale parameter and multi-horizon forecast checks in `GJRGARCHSkewTBaseline.fit_predict()` matching `precompute_frozen_gjr_anchor_panel`: finiteness of all fitted scalars/forecasts/quantiles, `omega >= -1e-8`, `alpha >= -1e-6`, `beta >= -1e-6`, `alpha + min(gamma, 0.0) >= -1e-5`, `0.0 <= persistence < 0.999`, `eta > 2.1`, `|lambda| < 0.99`, and `0 < sigma_cum <= 10.0 * sqrt(h) * max(std_r, 1e-4)`. Any violation logs a concise warning and falls back cleanly to `_empirical_sqrt_h_fallback`.

2. **Deterministic FNSPID News Hygiene & Config Keys (`t2-news-hygiene`, `src/data/dataset.py`, `configs/data/fnspid_stage1.yaml`, `tests/test_sprint412_news_hygiene_smoke.py`):**
   - Added `is_valid_english_financial_text` (rejecting Cyrillic `Lenta.ru` text, `< 20` chars, URL-only, and boilerplate stubs), `TICKER_SYMBOL_ALIASES` / `resolve_ticker_aliases` (`FB <-> META`, `GOOGL <-> GOOG`), `recover_explicit_ticker_symbols` (strictly matching explicit `(NASDAQ:TICKER)`, `(NYSE:TICKER)`, `(AMEX:TICKER)`, `NASDAQ:TICKER`, `NYSE:TICKER`, `$TICKER` tags intersected with active universe tickers — zero fuzzy guessing), and single-session `deduplicate_session_texts` (Jaccard token similarity `>= 0.85` tracking `raw_msg_count` vs `dedup_msg_count`). Kept `tickers.paper` (`61`) and `tickers.dev` (`15`) untouched.

3. **Weekend/Off-Hours Session Timing, Stratified Recency Packing & Hawkes Gated-MIL (`t3-hawkes-mil`, `src/data/news_binding.py`, `src/data/indexed_text_bags.py`, `src/models/text_mil.py`, `tests/test_sprint412_hawkes_mil_and_binding_smoke.py`):**
   - Added DST-aware `bind_news_to_sessions_with_timing` computing causal `age_hours = clip((Close(t) - ts_article) / 3600.0, 0.0, 168.0)` and `is_offhours = 1.0` iff `ts_article < Open(t)=09:30 ET` (covering after-hours, overnight, weekends, and holidays).
   - Extended `pack_daily_news_bags` with `stratified_recency=True`: retains up to `M_max - M_max // 2` most recent regular-session (`intraday`) articles and up to `M_max // 2` most recent `offhours` articles with cross-pool recency backfill so breaking Monday news is never evicted by Friday wire floods.
   - Extended `IndexedTextBagStore` with optional `slot_age_hours` & `slot_is_offhours` (zero-defaulting for legacy caches) and upgraded `GatedAttentionMILTextEncoder` (`use_temporal_decay: bool = True`) with learnable Hawkes logit modulation `-softplus(alpha_age) * log1p(age_hours) + beta_offhours * is_offhours` (`alpha_age` init `-6.0`, `beta_offhours` init `0.0`), preserving the `17D` (`d_out + 1`) contract.

4. **Clean 100-Ticker Universe (`paper_clean`) & Text-Cache Pipeline Integration (`t4-cache-universe`, `src/data/stage1_cache.py`, `scripts/prepare_stage1_cache.py`, `tests/test_sprint412_cache_and_universe_smoke.py`):**
   - Added `select_clean_liquid_universe`, `save_clean_universe_manifest`, and `load_clean_universe_manifest` requiring `>= 98%` valid finite positive OHLCV bars on the `2015-01-01..2023-12-31` SPY calendar AND `>= 2` tradable `Val-2` & `Test` origins on all walk-forward folds (`1, 2, 3`) plus tradability at `calendar[-1]` (**zero dead/delisted Test tickers**), ranked strictly causally by **Fold-1 Train (`<= 2019-12-31`) median daily dollar volume**.
   - Integrated pre-FinBERT English filtering, single-session Jaccard deduplication, stratified recency packing, and `bag_age_hours` / `bag_is_offhours` / `raw_msg_count` persistence into `build_fold_text_bag_cache`, `save_stage1_text_bag_cache`, and `load_stage1_text_bag_cache` (with zero-fill fallback for legacy `.npz` files), plus CLI flags in `scripts/prepare_stage1_cache.py`.

5. **Direct-Head `scalehead` Parity, Weekly Lookback Grid `L ∈ {20, 60, 120}`, Hawkes `M3` Wiring, Recency/SWA & `paper_clean` Consumer Support (`t5-scalehead-grid-train`, `src/training/train.py`, `scripts/run_stage1_matrix.py`, `scripts/run_stage1_econometric.py`, `configs/train/default.yaml`):**
   - Registered `timexer_m1_1_scalehead` and `timexer_m1_1_scalehead_har` (`use_horizon_scale_head=true`, `train.lr=0.0002`, `train.head_lr_mult=0.1`, decoupled linear/HAR/scale head LR under `crps_norm`, keeping `timexer_m1_1` / `timexer_m1_1_har` untouched).
   - Registered weekly-aligned lookback grid `L ∈ {20 (P=5,S=5), 60 (P=10,S=5), 120 (P=20,S=10)}` across **both** `timexer_m1_lowrank_no_har` and `timexer_m1_1_scalehead`, plus `itransformer_qr_L60`/`L120` and `timexer_m3_lowrank_L60_hawkes` vs `timexer_m3_lowrank_L60_no_decay` (`37` ablation specs total).
   - Added optional causal Train-only `train.recency_halflife_days` (`E_train[w] == 1.0`, `Val-1`/`Val-2`/`Test` unweighted), optional `Val-1`-only `train.swa_last_k` top-`k` checkpoint averaging, Hawkes telemetry (`text_hawkes_alpha`, `text_hawkes_beta_offhours`), and end-to-end `--ticker-set paper_clean` manifest resolution in `train.py`, `run_stage1_matrix.py`, and `run_stage1_econometric.py`.

## Grounding
- `[data/fnspid.pdf | p. 2 Table 1 & p. 5 Fig. 5]`: `5.10%` Russian (`Lenta.ru`) language share and `62.46%` missing-symbol share in raw FNSPID news.
- `[models/multimodal/Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)]`: Hawkes temporal decay over elapsed text arrival times.
- `[models/multimodal/Ilse_2018_Attention_MIL.pdf | p. 4 | Eq. (9)]`: Gated-attention MIL pooling.
- `[models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | pp. 2, 4]`: Short- vs long-memory volatility horizons (`L ∈ {20, 60, 120}`).
- `[models/evaluation/Patton_Ziegel_Chen_2019_FZ0_ES.pdf | pp. 5-6 | Eq. (6)]`: Strict negative VaR/ES joint loss domain.

## Rejected Alternatives
- **Ranking `paper_clean` liquidity over full `2015–2023` dollar volume:** Rejected because selecting top-100 stocks by `2020–2023` volume introduces post-split winner/volume lookahead bias; ranking strictly on Fold-1 Train (`<= 2019-12-31`) while requiring valid OHLCV continuity preserves causality.
- **Fuzzy company-name NER matching for missing `Stock_symbol` rows:** Rejected to avoid false cross-ticker attribution; `recover_explicit_ticker_symbols` is off by default (`recover_missing_symbols: false`) and strictly restricted to explicit exchange/cashtag tokens when enabled.
- **Mutating `timexer_m1_1` in place:** Rejected; adding `timexer_m1_1_scalehead` preserves bit-identical Sprint 4.11 traceability alongside calibrated direct-head parity.

## Verification Results
- `ruff`: `uv run ruff check` across all 16 modified/created source, script, and test files -> `All checks passed!`
- `mypy`: `uv run mypy --ignore-missing-imports` across all 10 modified source/script files -> `Success: no issues found in 10 source files`
- `full-pytest`: `uv run pytest -q --tb=short` -> `408 passed, 81 warnings in 161.38s` (`+35` new Sprint 4.12 unit & end-to-end tests, `0` failures)
- `forbidden-diff`: `git diff 54f0578..a357437 -- configs/model/timexer_qr.yaml pyproject.toml uv.lock` -> empty.

## Consequences
- Runpod execution now starts by building the clean 100-ticker `paper_clean` panel + cleaned Hawkes text-bag caches (`scripts/prepare_stage1_cache.py --ticker-set paper_clean`), followed by Phase 0 CQR audit and the Phase 1 (`seed=42`, folds `1–3`) fast gate comparing both `timexer_m1_1_scalehead` and `timexer_m1_lowrank` across `L ∈ {20, 60, 120}` plus `M3` Hawkes-MIL vs non-decay `M3` against `gjr_garch_frozen` and guarded rolling `gjr_garch`.
