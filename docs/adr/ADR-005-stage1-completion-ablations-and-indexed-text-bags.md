# ADR-005: Stage 1 Completion (Econometric CLI, 4-Axis Ablations, Indexed Text Bags & Matrix Driver)

- **Date:** 2026-12-02
- **Status:** Accepted
- **Sprint:** Sprint 4

## Context
After Sprint 3, the core neural pipeline ran on Runpod NVIDIA L4 (`ITERATION EXP`: `TimeXer-QR M3` & `M0`, `seed=42`, folds `1–3`), confirming functional correctness while surfacing four remaining blockers before completing Stage 1 experimentally and advancing to Stage 2:
1. **Econometric baselines (`QR-Ridge`, `GJR-GARCH(1,1) Skew-t`, `CAViaR-AS`)** lacked a CLI runner reading `.npz` panel caches and emitting `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, and `summary.json`.
2. **Missing 4-axis Stage 1 ablations (`Диплом_v2.md` §5.2.2, Table 5.2):** `M2` (early text concat), `T1` (naive daily `FinBERT` mean pooling), `N0`/`N1` (`Softplus` increments)/`N2` (isotonic `PAVA`), `D1` (recursive $h=1\to 10$), and `C0`/`C1` (static `Split-CQR` on `Val-2`).
3. **Multimodal `/dev/shm` bottleneck (~4.6 GB/batch):** passing dense sliding-window `bag_embs` tensors `[B, N, L, M, 768]` through `DataLoader` overflowed `/dev/shm` (`33 GiB`) at `num_workers=4` and forced `num_workers=0` (~100 s/epoch on L4).
4. **Full matrix execution orchestrability:** needed a resume-safe matrix generator/runner spanning all Table 5.1 models and Table 5.2 ablations across folds `1–3` and 5 seeds (`42, 123, 456, 789, 2024`).

## Decision
Completed all remaining Stage 1 code and deferred Stage 2 (`SOCP` + `LoRA`) cleanly to Sprint 5 across two DAG waves:
1. **Econometric Baselines CLI Runner (`t1-econometric-cli-runner`, `src/training/econometric_runner.py`, `scripts/run_stage1_econometric.py`):**
   - Implemented `ECONOMETRIC_MODELS`, strictly causal `predict_econometric_split`, and `run_stage1_econometric_fold` over `stage1_panel_{ticker_set}_fold{f}.npz` and `stage1_walk_forward_splits`, running `calibrate_panel_asymmetric_cqr_aci` + `evaluate_stage1_scores` and emitting `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, `metrics.json`, and `summary.json`.
2. **Stage 1 Model-Side Ablations (`t2-stage1-model-ablations`, `src/models/timexer_qr.py`, `src/models/text_mil.py`, `configs/model/timexer_qr_{m2,d1}.yaml`):**
   - Added `pava_isotonic_projection`, `TimeXerQR` support for `mode='M2'` (early concatenation into `patch_proj`), `monotonicity_mode in {'none','softplus','pava','chernozhukov'}`, and `decoding_mode in {'direct','recursive'}` (`D1` 1-step rollout feeding back standardized median), plus `NaiveMeanTextEncoder` (`T1`) and Hydra configs `timexer_qr_m2.yaml` / `timexer_qr_d1.yaml`.
3. **Axis 4 Calibration Modes (`t3-static-split-cqr-and-oos-axis4`, `src/evaluation/asymmetric_cqr_aci.py`, `src/evaluation/oos_pipeline.py`, `scripts/run_stage1_oos_eval.py`):**
   - Added `CALIBRATION_MODES`, `calibrate_panel_raw_passthrough` (`C0`), and `calibrate_panel_static_split_cqr` (`C1`, constant `Val-2` finite-sample quantile per ticker/horizon without ACI updates), wired into `stitch_calibrated_oos_folds` and `--calibration-mode` in `scripts/run_stage1_oos_eval.py`.
4. **Compact Indexed Text Bags (Option A: indexed by default) & Matrix Driver (`t4-indexed-text-bags-wiring-and-matrix-driver`, `src/data/indexed_text_bags.py`, `src/data/panel_dataset.py`, `src/training/train.py`, `scripts/run_stage1_matrix.py`):**
   - Added `IndexedTextBagStore` compacting dense `[T, N, M, ...]` news bags into unique non-empty `(date, ticker)` slots (`float16`/`float32`) + `cell_to_slot [T, N]` and encoding only unique non-empty slots per batch in `encode_windows` while preserving exact `text_encoder` gradients.
   - Chose **Option A**: `build_stage1_panel_loaders` defaults `cfg.data.text.get("indexed", True)` to `True` so even direct Hydra CLI runs (`python -m src.training.train ...`) pass only `date_idx` through `/dev/shm` and avoid ~4.6 GB/batch crashes; updated `tests/test_train_summary_smoke.py` to assert the indexed contract (`bag_embs` omitted from DataLoader batches, `text_bag_store is not None`).
   - Wired all Stage 1 ablations (`M2`, `T1`, `N0–N3`, `D1`, `C0–C2`) into `src/training/train.py` and added resume-safe `scripts/run_stage1_matrix.py` (`264` deterministic jobs across Table 5.1 & Table 5.2, skipping `summary.json` runs with `status == 'ok'` and `nan_detected == False`).

## Grounding
- Spec: `Articles/text/Диплом_v2.md` (§5.1.3 Table 5.1, §5.2.2 Table 5.2, §5.3.1 Table 5.3, Glossary p. 1108, 1119); `Articles/text/Драфт_отчета_v6.md` (§3.2, §5.2).
- Papers (`pdf-rag`): `[models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 3, 19, 21]` (Isotonization PAVA vs Rearrangement), `[models/TSmodels/Romano_2019_CQR.pdf | p. 4–5, 18 | Eq. (9)–(11), Lemma 2]`, `[models/TSmodels/Engle_Manganelli_2004_CAViaR_correct.pdf | p. 9, 33 | Eq. 5]`.
- Experiment Harness: `.agent/skills/05-remote-experiments/references/metrics-contract.md` and `scripts/compare_runs.py`.

## Rejected Alternatives
- **Defaulting `indexed=False` in `build_stage1_panel_loaders` (Option B):** Rejected because direct CLI invocations (`python -m src.training.train model=timexer_qr ...`) would still emit ~4.6 GB/batch dense `bag_embs` and crash `/dev/shm` unless an extra CLI override was passed.
- **Pre-encoding `FinBERT` text bags once before training:** Rejected because `GatedAttentionMILTextEncoder` (`FinBERTLayerMixer`, bottleneck, MIL attention) is trainable end-to-end; `IndexedTextBagStore` preserves exact per-step gradients while deduplicating shared window dates inside each batch.
- **Advancing to Stage 2 (`SOCP` + `LoRA`) before Stage 1 completion:** Explicitly deferred to Sprint 5 per project supervisor priority.

## Verification Results
- `ruff`: `uv run --with ruff ruff check ...` across all 11 Sprint 4 source files and 5 smoke test files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports ...` across all 11 Sprint 4 source files -> `Success: no issues found in 11 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `128 passed, 74 deselected in 84.77s (0:01:24)`
- `full-pytest`: `uv run pytest -q --tb=short` -> `202 passed, 42 warnings in 79.62s (0:01:19)`

## Consequences
- All Stage 1 models (Table 5.1) and all 4-axis ablations (Table 5.2) are code-complete, unit/smoke-verified, and `/experiment-orchestrator`-ready via `scripts/run_stage1_matrix.py`, `scripts/run_stage1_econometric.py`, `scripts/run_stage1_oos_eval.py`, and `scripts/compare_runs.py`.
- Next phase is full Stage 1 GPU execution on Runpod, followed by Sprint 5 (`Stage 2 Conformal Portfolio SOCP & LoRA`).
