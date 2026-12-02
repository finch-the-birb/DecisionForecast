# Sprint 4 Task Report: `t4-indexed-text-bags-wiring-and-matrix-driver`

- **Branch:** `sprint-4/t4-indexed-text-bags-wiring-and-matrix-driver`
- **Task ID:** `t4-indexed-text-bags-wiring-and-matrix-driver`
- **Authorized Paths:**
  - `src/data/indexed_text_bags.py`
  - `src/data/panel_dataset.py`
  - `src/training/train.py`
  - `scripts/run_stage1_matrix.py`
  - `tests/test_indexed_text_and_matrix_smoke.py`
  - `tests/test_train_summary_smoke.py` (parent-approved update for default indexed loader contract)
  - `docs/reports/sprint-4/task-t4-indexed-text-bags-wiring-and-matrix-driver.md`

## Summary of Changes

1. **Compact Indexed Text-Bag Store (`src/data/indexed_text_bags.py`):**
   - Implemented `IndexedTextBagStore` with `from_dense_arrays(bag_embs, bag_mask, msg_count, *, storage_dtype="float16")` and `encode_windows(date_idx, lookback, text_encoder, device) -> torch.Tensor`.
   - Compacts `[T, N, M, ...]` dense arrays into contiguous non-empty slot tensors (`float16` or `float32`) plus an `int32` lookup table `cell_to_slot [T, N]` (`-1` on empty days).
   - `encode_windows` extracts unique dates across `[end_idx - lookback, end_idx)`, runs `text_encoder` once per unique non-empty `(date, ticker)` slot, scatters out-of-place via `index_put` into `[U_dates, N, d_out + 1]` (zeros on empty cells), and gathers `[B_dates, N, lookback, d_out + 1]` `float32` while preserving autograd gradients to `text_encoder`.

2. **Indexed Mode in Panel Dataset (`src/data/panel_dataset.py`):**
   - Extended `SynchronizedPanelDataset.__init__` backward-compatibly with `text_bag_mode: Literal["dense", "indexed"] = "dense"` and `text_bag_store: IndexedTextBagStore | None = None`.
   - In `"indexed"` mode, `__getitem__` omits dense `bag_embs`, `bag_mask`, and `msg_count` tensors so `DataLoader` workers transmit only `date_idx [B_dates]` over `/dev/shm`. Default `"dense"` preserves all existing dataset tests.

3. **Stage 1 Training & Ablation Wiring (`src/training/train.py`):**
   - Updated `_resolve_model_spec` and `_model_uses_text` to support `M2` (`timexer_qr_m2`) and `D1` (`timexer_qr_d1`).
   - Updated `build_model` to forward `monotonicity_mode` (`none`/`softplus`/`pava`/`chernozhukov`) and `decoding_mode` (`direct`/`recursive`) to `TimeXerQR`.
   - Updated `build_text_encoder` to dispatch `data.text.aggregation` (`"gated_mil"` -> `GatedAttentionMILTextEncoder`, `"naive_mean"` -> `NaiveMeanTextEncoder`).
   - Updated `_load_optional_text_bags` and `build_stage1_panel_loaders` to skip loading text caches for unimodal models and default to `IndexedTextBagStore` + `text_bag_mode="indexed"` (`cfg.data.text.get("indexed", True)`, `storage_dtype="float16"`).
   - Updated `_resolve_panel_text`, `_unpack_panel_batch`, `train_stage1_epoch`, `evaluate_stage1_panel`, and `run_stage1_training` to resolve `IndexedTextBagStore` from the loader dataset (or explicit kwarg) while preserving dense `bag_embs` and precomputed `x_text` batch fallbacks.
   - Updated `_calibrate_and_score_test` and `run_stage1_training` to dispatch `train.calibration.mode` across `"raw"` (`C0`), `"static_split_cqr"` (`C1`), and `"asymmetric_cqr_aci"` (`C2`, default).

4. **Resume-Safe Stage 1 Matrix Driver (`scripts/run_stage1_matrix.py`):**
   - Implemented deterministic `Stage1Job` generator and CLI (`--suite {core,ablations,econometric,all}`, `--models`, `--folds`, `--seeds`, `--ticker-set`, `--data-root`, `--runs-dir`, `--outputs-root`, `--dry-run`, `--execute`, `--extra-hydra-override`, `--extra-econometric-arg`, `--stop-on-error`).
   - Covers all 3 Table 5.1 econometric baselines (`qr_ridge`, `gjr_garch`, `caviar_as`), all 8 Table 5.1 neural specs (`dlinear_qr`, `patchtst_qr`, `itransformer_qr`, `timexer_m1`, `dlinear_qr_timemmd`, `patchtst_qr_timemmd`, `timexer_late`, `timexer_m3`), and all 9 additional Table 5.2 4-axis ablation cells (`timexer_m0`, `timexer_m2`, `timexer_t1`, `timexer_n0`, `timexer_n1`, `timexer_n2`, `timexer_d1`, `timexer_c0`, `timexer_c1`) across folds `1–3` and seeds `(42, 123, 456, 789, 2024)` (264 total runs).
   - Automatically skips runs whose `runs_dir/<run_id>/summary.json` has `status == "ok"` and `nan_detected == False` (with finite metrics) and retries missing, failed, OOM, NaN, or corrupt runs.

5. **Smoke & Invariant Tests (`tests/test_indexed_text_and_matrix_smoke.py`, `tests/test_train_summary_smoke.py`):**
   - Added `tests/test_indexed_text_and_matrix_smoke.py` verifying `IndexedTextBagStore` parity vs dense `GatedAttentionMILTextEncoder` (`T2`) and `NaiveMeanTextEncoder` (`T1`) in `layer11`/`scalar_mix` and `float32`/`float16`, zero `bag_embs` in indexed DataLoader batches with non-zero gradients on `text_encoder`, Hydra composition + resume-safety in `--dry-run`/`--execute`, and 1-batch end-to-end `run_stage1_training` + `load_run_summary == "OK"` for `M2`, `T1`, `N1`, `N2`, `D1`, and `C1`.
   - Updated `tests/test_train_summary_smoke.py::test_stage1_cache_loaders_to_summary_end_to_end_smoke` for the default indexed DataLoader batch contract (`"bag_embs" not in first_batch` and `text_bag_store is not None`).

## Grounding

- `Articles/text/Диплом_v2.md` | Section 5.1.3 Table 5.1 & Section 5.2.2 Table 5.2
- `.agent/skills/05-remote-experiments/references/metrics-contract.md` | Minimal Envelope Schema
- `scripts/compare_runs.py` | `load_run_summary`
- `docs/sprint-plan.json` | Task `t4-indexed-text-bags-wiring-and-matrix-driver`

## Verification

1. **Ruff check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/data/indexed_text_bags.py src/data/panel_dataset.py src/training/train.py scripts/run_stage1_matrix.py tests/test_indexed_text_and_matrix_smoke.py tests/test_train_summary_smoke.py | head -n 60
   ```
   Output: `All checks passed!` (exit `0`)

2. **Mypy type check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/data/indexed_text_bags.py src/data/panel_dataset.py src/training/train.py scripts/run_stage1_matrix.py | head -n 60
   ```
   Output: `Success: no issues found in 4 source files` (exit `0`)

3. **Targeted smoke tests:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_indexed_text_and_matrix_smoke.py tests/test_train_summary_smoke.py tests/test_stage1_train_wiring_smoke.py tests/test_panel_basis_revin_smoke.py -q --tb=short
   ```
   Output: `40 passed in 10.48s` (exit `0`)

4. **Full test suite:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short
   ```
   Output: `202 passed, 42 warnings in 62.23s` (exit `0`)
