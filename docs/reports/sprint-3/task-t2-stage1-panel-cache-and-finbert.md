# Sprint 3 Task `t2-stage1-panel-cache-and-finbert` Report

## Changes Made

1. **`src/data/stage1_cache.py`**:
   - Added fold-isolated cache path helpers `stage1_panel_cache_path(root, ticker_set, fold_id)` (`root/cache/stage1_panel_{ticker_set}_fold{fold_id}.npz`) and `stage1_text_bag_cache_path(root, ticker_set, fold_id, *, layer_mode='layer11')` (`root/cache/stage1_text_bags_{ticker_set}_{layer_mode}_fold{fold_id}.npz`) with strict `fold_id >= 1` validation.
   - Implemented `load_ticker_ohlcv(prices_dir, ticker)` for case-insensitive FNSPID CSV loading, UTC-normalized dates, ascending sort, and deduplication.
   - Implemented `build_stage1_panel_arrays(...)` aligning all `N` tickers and causal SPY/VIX macro channels onto SPY's NYSE calendar without lookahead, zero-filling non-tradable ticker-days (`is_tradable_panel[t, k] == False`), reusing `compute_orthogonal_basis` and `compute_macro_exogenous` (zero TreeSHAP, zero rFFT), plus pickle-free atomic `save_stage1_panel_cache` / `load_stage1_panel_cache`.
   - Implemented `extract_finbert_hidden_states(...)` with lazy `transformers` import and attention-masked token mean pooling over encoder layer 11 (`[N_articles, 768]`) or top 4 layers 9–12 (`[N_articles, 4, 768]`).
   - Implemented `build_fold_text_bag_cache(...)` reusing `bind_news_to_sessions` (`16:00 America/New_York` Next-Session Binding) and `pack_daily_news_bags` with an injectable `encoder_fn`, plus `save_stage1_text_bag_cache` / `load_stage1_text_bag_cache`.

2. **`src/data/panel_dataset.py`**:
   - Extended `SynchronizedPanelDataset` with backward-compatible optional keyword arguments `bag_embs_panel=None`, `bag_mask_panel=None`, `msg_count_panel=None`.
   - When provided, `__getitem__` yields `bag_embs` `[N, L, M, ...]`, `bag_mask` `[N, L, M]`, and `msg_count` `[N, L]`; when omitted, numerical-only behavior is unchanged.

3. **`scripts/prepare_stage1_cache.py`**:
   - Added CLI (`prepare_stage1_caches` + `main`) loading `configs/data/fnspid_stage1.yaml` defaults to materialize fold-isolated Stage 1 panel and FinBERT text-bag `.npz` caches.

4. **`tests/test_stage1_panel_cache_smoke.py`**:
   - Added synthetic offline smoke tests in `tmp_path` verifying path/fold isolation, AST absence of TreeSHAP/rFFT, CSV loading, causal NYSE panel alignment & round-trip, offline mocked FinBERT pooling (`layer11` & `scalar_mix`), 16:00 ET Next-Session Binding + bag packing, 1-batch `SynchronizedPanelDataset` + `GatedAttentionMILTextEncoder` + `TimeXerQR(mode="M3")` backward gradient flow, and CLI execution.

## Grounding Citations

- `Articles/data/fnspid.pdf` (page 4): FNSPID news schema (`Date`, `Symbol`/`Stock_symbol`, `Headline`/`Article_title`, `Lsa_summary`) and per-ticker OHLCV CSVs.
- `Articles/models/text/FinBERT_Araci_2019.pdf` (page 4, §3.1.5): BERT-base 12 transformer encoder layers with 768D hidden states.
- `src/features/orthogonal_basis.py`: Causal 4-group orthogonal basis (`[T, 3]` endo + `[T, 12]` tech) and causal SPY/VIX macro alignment (`[T, 7]`).
- `src/data/news_binding.py`: DST-aware `16:00 America/New_York` Next-Session Binding (`bind_news_to_sessions`) and fixed-capacity bag packing (`pack_daily_news_bags`).

## Verification

- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/data/stage1_cache.py src/data/panel_dataset.py scripts/prepare_stage1_cache.py tests/test_stage1_panel_cache_smoke.py | head -n 60`
  -> `All checks passed!` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/data/stage1_cache.py src/data/panel_dataset.py scripts/prepare_stage1_cache.py | head -n 60`
  -> `Success: no issues found in 3 source files` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_stage1_panel_cache_smoke.py tests/test_panel_basis_revin_smoke.py -q --tb=short`
  -> `12 passed in 2.04s` (exit 0)
- `UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short`
  -> `144 passed, 35 warnings in 12.35s` (exit 0)
