# Next Step — Stage 1 Experiment Execution & Sprint 4 (Stage 2 SOCP + LoRA) Handoff

**Updated:** 2026-12-02  
**Completed Sprint:** Sprint 3 (Stage 1 Panel/FinBERT Caches, Stitched OOS 2021–2023 Evaluation Runner, Deterministic `summary.json` Envelope & Train Wiring)  
**Related ADR:** `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`

## 1. Completed in Sprint 3
- `t1-run-summary-envelope`: Added `src/utils/run_summary.py` (`VALID_STATUSES`, `resolve_git_sha`, `sanitize_flat_metrics` with RFC-8259 `allow_nan=False`, `classify_exception_status`, atomic `write_run_summary`) strictly compatible with `scripts/compare_runs.py` and `.agent/skills/05-remote-experiments/references/metrics-contract.md` (`6` smoke tests).
- `t2-stage1-panel-cache-and-finbert`: Added `src/data/stage1_cache.py` (causal SPY-calendar OHLCV+macro `.npz` cache builder, lazy `FinBERT` `layer11`/`scalar_mix` hidden-state extractor, fold-isolated `_fold{f}` `16:00 America/New_York` news bags), extended `SynchronizedPanelDataset` (`src/data/panel_dataset.py`) with optional `bag_embs`/`bag_mask`/`msg_count`, and added CLI `scripts/prepare_stage1_cache.py` (`6` new smoke tests; `12 passed` with `test_panel_basis_revin_smoke.py`).
- `t3-stage1-oos-eval-runner`: Added `src/evaluation/oos_pipeline.py` (`FoldPredictions`, `stitch_calibrated_oos_folds`, `audit_stitched_oos_model`, `compare_stitched_oos_models`, `run_oos_evaluation_and_emit_summary`) and CLI `scripts/run_stage1_oos_eval.py` for stitched `2021–2023` OOS scoring + econometric backtesting (`LR_uc`, `LR_cc`, `DQ_OOS`, Wilson `HMP`, left-tail `Z_2`, `DM`/`GW` HAC, `Holm-Bonferroni`, `MCS`) + `summary.json` (`5` smoke tests).
- `t4-train-summary-and-text-cache-wiring`: Wired fold-isolated panel & `FinBERT` text-bag cache loading into `build_stage1_panel_loaders`, added `val2_predictions.pt` export, and added deterministic `summary.json` emission (`ok`/`failed`/`oom`/`nan_detected`) in `run_stage1_training` (`src/training/train.py`, `8` new smoke tests; `19 passed` with `test_stage1_train_wiring_smoke.py`).
- **Verification:** `ruff: pass | mypy: pass (7 files) | smoke-test: 84 passed (74 deselected) | full pytest: 158 passed (38 warnings)`

## 2. Ready Next Actions
1. **Option A — Run Stage 1 GPU Experiments via `/experiment-orchestrator`:**
   - Precache fold-isolated FNSPID OHLCV+SPY/VIX panels and FinBERT news bags via `scripts/prepare_stage1_cache.py` on Runpod GPU.
   - Train Stage 1 models (`TimeXer-QR` `M0`/`M1`/`M3`, `TimeXer-Late`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `Time-MMD` Late Fusion) with `run_stage1_training` (emitting `val2_predictions.pt`, `test_predictions.pt`, and `artifacts/runs/<run_id>/summary.json`).
   - Run stitched `2021–2023` OOS statistical audit & model comparison via `scripts/run_stage1_oos_eval.py` and aggregate all runs with `uv run python scripts/compare_runs.py`.
2. **Option B — Plan & Implement Stage 2 (`SOCP` + `LoRA`) in Sprint 4:**
   - Trajectory Funnel + differentiable `SOCP` conformal portfolio layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$) trained on `Val-2`, Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtesting (`Sharpe`, `Sortino`, `MaxDD`, `CVaR`).

## 3. Ready-to-Use Prompt for Sprint 4
> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 4 (Stage 2 Conformal Portfolio SOCP & LoRA)**.
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`.
> 2. Run the baseline audit (`uv run --with ruff ruff check src/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/ | head -n 60`, `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`, and `uv run pytest -q --tb=short`).
> 3. Ground Stage 2 Trajectory Funnel, differentiable `SOCP` portfolio optimization layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$), Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtest metrics against `Articles/text/Драфт_отчета_v6.md` (§6–7), `Articles/text/Диплом_v2.md` (§5.3), and `pdf-rag` MCP.
> 4. Slice the work into 3–4 disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s (preserving Stage 1 modules and `/experiment-orchestrator` `summary.json` compatibility).
