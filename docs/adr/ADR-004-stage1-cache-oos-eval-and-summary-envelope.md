# ADR-004: Stage 1 Real-Data Panel/FinBERT Caches, Stitched OOS Evaluation, and Run Summary Envelope

- **Date:** 2026-12-02
- **Status:** Accepted
- **Sprint:** Sprint 3

## Context
Sprint 2 delivered per-ticker $h$-lagged asymmetric `CQR + ACI`, distributional/tail scoring, econometric backtests, the full Stage 1 baseline matrix, and Hydra training wiring in `src/training/train.py`. Three operational gaps remained before running Stage 1 experiments on Runpod GPU (`FNSPID` 61 tickers + `SPY`/`VIX` + `FinBERT`) and harvesting runs via `/experiment-orchestrator`:
1. Building fold-isolated real-data `.npz` caches (`stage1_panel_{ticker_set}_fold{f}.npz` and `_fold{f}` `FinBERT` text bags bound to `16:00 America/New_York`) and wiring text bags into `SynchronizedPanelDataset` / `build_stage1_panel_loaders`.
2. Stitching `Val-2 -> Test` predictions chronologically across walk-forward folds (`2021–2023` OOS) with strict fold-isolated calibration and running the complete Stage 1 scoring + econometric audit CLI (`LR_uc`, `LR_cc`, `DQ_OOS`, Wilson `HMP`, left-tail `Z_2`, panel `DM`/`GW` NW-HAC, `Holm-Bonferroni`, Hansen `MCS`).
3. Emitting deterministic RFC-8259 `artifacts/runs/<run_id>/summary.json` envelopes (`ok`/`failed`/`oom`, `nan_detected`, flat finite metrics) compatible with `scripts/compare_runs.py`, plus `val2_predictions.pt` for downstream OOS stitching.

## Decision
Implemented and integrated Stage 1 data readiness, OOS 2021–2023 evaluation, and run summary emission across two DAG waves, while explicitly deferring Stage 2 (`SOCP` + `LoRA` + portfolio backtest) to Sprint 4:
1. **Deterministic Run Summary Envelope (`t1-run-summary-envelope`, `src/utils/run_summary.py`):**
   - Added `VALID_STATUSES`, `resolve_git_sha`, `sanitize_flat_metrics` (coerces 0D torch/numpy scalars, converts non-finite floats to `None` while returning `has_non_finite` so JSON stays strict RFC-8259 with `allow_nan=False`), `classify_exception_status`, and atomic `write_run_summary` via temporary sibling file + `os.replace`.
2. **Stage 1 Real-Data Panel & FinBERT Bag Caches (`t2-stage1-panel-cache-and-finbert`, `src/data/stage1_cache.py`, `src/data/panel_dataset.py`, `scripts/prepare_stage1_cache.py`):**
   - Implemented `stage1_panel_cache_path`, `stage1_text_bag_cache_path` (enforcing `fold_id >= 1`), `load_ticker_ohlcv`, causal SPY-calendar panel alignment (`build_stage1_panel_arrays` -> `endo_panel [T, N, 3]`, `exo_panel [T, N, 19]`, `close_panel [T, N]`, `is_tradable_panel [T, N]`), lazy `extract_finbert_hidden_states` (`layer11` `[N, 768]` or `scalar_mix` `[N, 4, 768]`), and `build_fold_text_bag_cache` reusing `bind_news_to_sessions` (`16:00 America/New_York`) and `pack_daily_news_bags`.
   - Extended `SynchronizedPanelDataset` with backward-compatible `bag_embs_panel`, `bag_mask_panel`, and `msg_count_panel`, plus CLI `scripts/prepare_stage1_cache.py`.
3. **Stitched OOS 2021–2023 Evaluation Runner (`t3-stage1-oos-eval-runner`, `src/evaluation/oos_pipeline.py`, `scripts/run_stage1_oos_eval.py`):**
   - Implemented `FoldPredictions`, `stitch_calibrated_oos_folds` (fold-isolated `Val-2` calibration via `calibrate_panel_asymmetric_cqr_aci` followed by chronological `Test` stitching), `audit_stitched_oos_model` (`raw_*`/`cal_*` metrics + per-ticker `p >= 0.05` pass rates for left/right `LR_uc`, `LR_cc`, `DQ_OOS` via `non_overlapping_hmp_test`, and left-tail-only `acerbi_szekely_z2`), `compare_stitched_oos_models` (`panel_diebold_mariano`, `panel_giacomini_white` with `L_HAC = h - 1`, `holm_bonferroni`, `model_confidence_set` with `block_len = max(h, 10)`), `run_oos_evaluation_and_emit_summary`, and CLI `scripts/run_stage1_oos_eval.py`.
4. **Training Text-Cache & Summary Wiring (`t4-train-summary-and-text-cache-wiring`, `src/training/train.py`):**
   - Wired `stage1_panel_cache_path` / `load_stage1_panel_cache` and fold-isolated `stage1_text_bag_cache_path` / `load_stage1_text_bag_cache` into `build_stage1_panel_loaders` (raising `FileNotFoundError` when multimodal models lack text caches), saved `val2_predictions.pt`, and wrapped `run_stage1_training` to always emit `summary.json` (covering `ok`, `nan_detected`, `failed`, and `oom`).

## Grounding
- Spec: `Articles/text/Диплом_v2.md` (§5.1.1–5.1.2, §5.2.1–5.2.3, §6.4); `Articles/text/Драфт_отчета_v6.md` (§3.1, §3.3, §4.1–4.4).
- Papers (`pdf-rag`): `[data/fnspid.pdf | p. 4–5 | Table 2 & News schema]` (`Date`, `Symbol`, `Headline`, `Lsa_summary`), `[models/text/FinBERT_Araci_2019.pdf | p. 4 | §3.1.5]` (12 layers, 768D).
- Experiment Contract: `.agent/skills/05-remote-experiments/references/metrics-contract.md` and `scripts/compare_runs.py`.

## Rejected Alternatives
- **Serializing raw `NaN`/`Inf` into `summary.json`:** Rejected because strict JSON parsers and downstream tools fail on non-RFC-8259 floats; instead `sanitize_flat_metrics` coerces non-finite values to `null` and sets `nan_detected: true` so `scripts/compare_runs.py` reliably renders `INVALID (nan)`.
- **Fitting CQR/ACI across already-stitched multi-fold OOS series:** Rejected to prevent cross-fold leakage between years; each fold calibrates strictly on its own `Val-2` window ($M=250$) before `Test` trajectories are stitched chronologically.
- **Pulling Stage 2 `SOCP` + `LoRA` into Sprint 3:** Deferred to Sprint 4 to keep Sprint 3 within 4 disjoint worker tasks and preserve the two-stage experimental progression in `Диплом_v2.md` §6.4.

## Verification Results
- `ruff`: `uv run --with ruff ruff check src/utils/run_summary.py src/data/stage1_cache.py src/data/panel_dataset.py scripts/prepare_stage1_cache.py src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py src/training/train.py tests/test_run_summary_smoke.py tests/test_stage1_panel_cache_smoke.py tests/test_stage1_oos_eval_smoke.py tests/test_train_summary_smoke.py` -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports src/utils/run_summary.py src/data/stage1_cache.py src/data/panel_dataset.py scripts/prepare_stage1_cache.py src/evaluation/oos_pipeline.py scripts/run_stage1_oos_eval.py src/training/train.py` -> `Success: no issues found in 7 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `84 passed, 74 deselected in 12.75s`
- `full-pytest`: `uv run pytest -q --tb=short` -> `158 passed, 38 warnings in 15.75s`

## Consequences
- Stage 1 is now end-to-end runnable from raw FNSPID OHLCV/news + `SPY`/`VIX` through training (`run_stage1_training`), stitched OOS 2021–2023 evaluation (`run_stage1_oos_eval.py`), and cross-run comparison (`scripts/compare_runs.py`).
- Sprint 4 can focus exclusively on Stage 2 conformal portfolio `SOCP`, Trajectory Funnel, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$), Stage 2 baselines, and fixed-calendar portfolio backtesting.
