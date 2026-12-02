# Next Step — Full Stage 1 GPU Matrix Execution & Sprint 5 (Stage 2 SOCP + LoRA) Handoff

**Updated:** 2026-12-02  
**Completed Sprint:** Sprint 4 (Stage 1 Completion: Econometric CLI, 4-Axis Ablations, `IndexedTextBagStore` Throughput Fix & Resume-Safe Matrix Driver)  
**Related ADR:** `docs/adr/ADR-005-stage1-completion-ablations-and-indexed-text-bags.md`

## 1. Completed in Sprint 4
- `t1-econometric-cli-runner`: Added `src/training/econometric_runner.py` and CLI `scripts/run_stage1_econometric.py` wrapping `QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, and `CAViaRASBaseline` on `stage1_panel_{ticker_set}_fold{f}.npz` with causal rolling splits, `Val-2 -> Test` CQR+ACI, `.pt` exports, and `summary.json` (`8` smoke tests).
- `t2-stage1-model-ablations`: Added `M2` early concat, `N0/N1/N2/N3` monotonicity (`pava_isotonic_projection`, `softplus`), `D1` recursive rollout in `src/models/timexer_qr.py`, `NaiveMeanTextEncoder` (`T1`) in `src/models/text_mil.py`, plus `configs/model/timexer_qr_{m2,d1}.yaml` (`27` smoke tests across model suites).
- `t3-static-split-cqr-and-oos-axis4`: Added `CALIBRATION_MODES`, `C0` (`calibrate_panel_raw_passthrough`), and `C1` (`calibrate_panel_static_split_cqr`) in `src/evaluation/asymmetric_cqr_aci.py`, wired `calibration_mode` through `stitch_calibrated_oos_folds` (`src/evaluation/oos_pipeline.py`) and `--calibration-mode` in `scripts/run_stage1_oos_eval.py` (`18` smoke tests across CQR/OOS suites).
- `t4-indexed-text-bags-wiring-and-matrix-driver`: Added `IndexedTextBagStore` (`src/data/indexed_text_bags.py`) and `indexed` mode in `SynchronizedPanelDataset` (`src/data/panel_dataset.py`), wired all Stage 1 ablations & indexed-by-default loaders into `src/training/train.py`, updated `tests/test_train_summary_smoke.py`, and added resume-safe `scripts/run_stage1_matrix.py` (`264` deterministic jobs, `40` smoke tests across wiring/indexed suites).
- **Verification:** `ruff: pass | mypy: pass (11 files) | smoke-test: 128 passed (74 deselected) | full pytest: 202 passed (42 warnings)`

## 2. Immediate Next Action — Full Stage 1 Matrix on Runpod (`/experiment-orchestrator`)
Stage 1 code is now 100% complete. Before launching Runpod:
1. Ensure clean git working tree and push `feat/phase2-timexer` (`git push origin feat/phase2-timexer`).
2. Run `/experiment-orchestrator` using the prompt in Section 3 below to execute econometric baselines + core neural pool + 4-axis ablations across folds `1–3` and seeds `{42, 123, 456, 789, 2024}` (reusing any already-completed `summary.json` runs with `status == "ok"` via `scripts/run_stage1_matrix.py`), run stitched `2021–2023` OOS audits via `scripts/run_stage1_oos_eval.py`, harvest `summary.json`, aggregate via `scripts/compare_runs.py`, and tear down the Runpod pod.

## 3. Ready-to-Use Prompt for Full Stage 1 GPU Run (`/experiment-orchestrator`)

> Run `/experiment-orchestrator` on branch `feat/phase2-timexer` to execute and evaluate the complete **Stage 1** benchmark (`FNSPID` `paper` = 61 tickers, folds `1–3`, `L=96, H=10, Q=15`).
>
> 1. **Phase 1 (Pre-flight):** verify `git status -s` is clean, `feat/phase2-timexer` is pushed to `origin`, and run `uv run --with ruff ruff check src/ scripts/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/training/econometric_runner.py src/data/indexed_text_bags.py src/training/train.py | head -n 60`, and `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`. Abort if any check fails or uncommitted edits exist.
> 2. **Phase 2 (Provision & Sync):** check active Runpod pods attached to `/workspace` (or ask my confirmation with GPU type and `$/hr` before starting/creating), run `uv run scripts/pod_sync_ssh.py --pod-id <pod_id>`, and sync `/workspace/project` to `feat/phase2-timexer` (ensuring `artifacts/runs/` from `ITERATION EXP` on the pod are preserved so `scripts/run_stage1_matrix.py` resumes rather than re-running completed `ok` jobs).
> 3. **Phase 3 (Execution in `tmux`):**
>    - Verify/build Stage 1 panel & `FinBERT` caches:
>      `uv run python scripts/prepare_stage1_cache.py --ticker-set paper --folds 1 2 3`
>    - Inspect pending jobs first:
>      `uv run python scripts/run_stage1_matrix.py --suite all --ticker-set paper --dry-run`
>    - Run econometric baselines and core Stage 1 neural models (then ablations) inside detached `tmux` with resume-safety (`num_workers=4` is now safe thanks to `IndexedTextBagStore`):
>      `uv run python scripts/run_stage1_matrix.py --suite econometric --ticker-set paper --execute`
>      `uv run python scripts/run_stage1_matrix.py --suite core --ticker-set paper --seeds 42 123 456 789 2024 --execute`
>      `uv run python scripts/run_stage1_matrix.py --suite ablations --ticker-set paper --seeds 42 123 456 789 2024 --execute`
>    - Run stitched OOS `2021–2023` econometric & statistical comparison (`scripts/run_stage1_oos_eval.py`) across Table 5.1 models and Table 5.2 ablations (including `--calibration-mode raw`, `static_split_cqr`, `asymmetric_cqr_aci`).
> 4. **Phase 4 (Harvest & Mandatory Teardown):** download only `artifacts/runs/<run_id>/summary.json` (plus `oos_report.json` if emitted), aggregate locally with `uv run python scripts/compare_runs.py`, and stop the Runpod pod immediately via Runpod MCP.

## 4. Deferred Prompt Template for Sprint 5 (Stage 2 Conformal Portfolio SOCP & LoRA)

> *(Run ONLY after the complete Stage 1 GPU matrix and OOS statistical audit are finished.)*
> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 5 (Stage 2 Conformal Portfolio SOCP & LoRA)**.
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and `docs/adr/ADR-005-stage1-completion-ablations-and-indexed-text-bags.md`.
> 2. Run the baseline audit (`uv run --with ruff ruff check src/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/ | head -n 60`, `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`, and `uv run pytest -q --tb=short`).
> 3. Ground Stage 2 `Cal-0..Cal-5`, `Port-0..Port-5`, Trajectory Funnel, differentiable `SOCP` portfolio optimization layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$), Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtesting against `Articles/text/Драфт_отчета_v6.md` (§6–7), `Articles/text/Диплом_v2.md` (§5.3), and `pdf-rag` MCP.
> 4. Slice the work into 3–4 disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s (preserving Stage 1 modules and `/experiment-orchestrator` `summary.json` compatibility).
