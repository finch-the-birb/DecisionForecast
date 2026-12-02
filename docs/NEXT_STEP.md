# Next Step — Sprint 4 (Stage 1 Completion) & Sprint 5 (Stage 2 SOCP + LoRA) Handoff

**Updated:** 2026-12-02  
**Completed Sprint:** Sprint 3 (Stage 1 Panel/FinBERT Caches, Stitched OOS 2021–2023 Evaluation Runner, Deterministic `summary.json` Envelope & Train Wiring)  
**Related ADR:** `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`

## 1. Completed in Sprint 3 & Findings from First Runpod Control Run (`ITERATION EXP`)
- `t1-run-summary-envelope`: Added `src/utils/run_summary.py` (`VALID_STATUSES`, `resolve_git_sha`, `sanitize_flat_metrics` with RFC-8259 `allow_nan=False`, `classify_exception_status`, atomic `write_run_summary`) compatible with `scripts/compare_runs.py` (`6` smoke tests).
- `t2-stage1-panel-cache-and-finbert`: Added `src/data/stage1_cache.py`, extended `SynchronizedPanelDataset` (`src/data/panel_dataset.py`) with optional `bag_embs`/`bag_mask`/`msg_count`, and added CLI `scripts/prepare_stage1_cache.py` (`6` new smoke tests; `12 passed` with `test_panel_basis_revin_smoke.py`).
- `t3-stage1-oos-eval-runner`: Added `src/evaluation/oos_pipeline.py` and CLI `scripts/run_stage1_oos_eval.py` for stitched `2021–2023` OOS scoring + econometric backtesting (`LR_uc`, `LR_cc`, `DQ_OOS`, Wilson `HMP`, left-tail `Z_2`, `DM`/`GW` HAC, `Holm-Bonferroni`, `MCS`) + `summary.json` (`5` smoke tests).
- `t4-train-summary-and-text-cache-wiring`: Wired fold-isolated panel & `FinBERT` text-bag cache loading into `build_stage1_panel_loaders`, added `val2_predictions.pt` export, and added deterministic `summary.json` emission in `run_stage1_training` (`src/training/train.py`, `8` new smoke tests; `19 passed` with `test_stage1_train_wiring_smoke.py`).
- **Verification:** `ruff: pass | mypy: pass (7 files) | smoke-test: 84 passed (74 deselected) | full pytest: 158 passed (38 warnings)`
- **Control Run Finding (`ITERATION EXP`, Runpod NVIDIA L4):** The first live control run (`TimeXer-QR M3` & `M0`, `seed=42`, folds `1–3`) surfaced a major multimodal throughput bottleneck: dense `[B, N, L, M, 768]` `float32` `bag_embs` batches weigh ~4.6 GB/batch (mostly empty-day zeros + 96x sliding-window duplication), overflowing `/dev/shm` (`33 GiB`) with `num_workers=4` and forcing `num_workers=0` (~100 s/epoch on L4).

## 2. Roadmap — Strict Stage 1 Completion Before Stage 2
1. **Sprint 4 — Stage 1 Completion (Code + Throughput + Full Matrix Readiness):**
   - **Econometric Baselines CLI Runner:** Wrap `QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, and `CAViaRASBaseline` (`src/models/baselines_econometric.py`) into a CLI (`scripts/run_stage1_econometric.py`) reading `stage1_panel_{ticker_set}_fold{f}.npz` and emitting `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, and `artifacts/runs/<run_id>/summary.json` compatible with `scripts/run_stage1_oos_eval.py` and `scripts/compare_runs.py`.
   - **Missing Stage 1 4-Axis Ablations (`Articles/text/Диплом_v2.md` §5.2.2, Table 5.2):**
     - Axis 1: `M2` (early concatenation of `17D` text features with numeric features, without Cross-Attention).
     - Axis 2: `T1` (naive daily `FinBERT` mean-pooling over `bag_mask` instead of `GatedAttentionMILTextEncoder`).
     - Axis 3: `N1` (`Softplus` quantile increments from $\tau_1=0.005$) and `N2` (inference-only isotonic `PAVA` projection).
     - Axis 4: `D1` (recursive $h=1 \to 10$ decoding vs. direct `D2`) and `C1` (static `Split-CQR` calibrated once on `Val-2` vs. `C0` raw and `C2` $h$-lagged asymmetric `CQR + ACI`).
   - **Multimodal `bag_embs` Memory/Throughput Optimization:** Eliminate ~4.6 GB/batch dense window duplication and `/dev/shm` overflow (encode only unique/non-empty `(date, ticker)` slots in each batch and/or support compact `float16` bag storage/transfer) without altering `GatedAttentionMILTextEncoder` mathematics.
   - **Resume-Safe Stage 1 Matrix Runner:** Deterministic driver for `/experiment-orchestrator` covering all Table 5.1 models, Table 5.2 ablations, folds `1–3`, and 5 seeds (`42, 123, 456, 789, 2024`), automatically skipping completed runs whose `artifacts/runs/<run_id>/summary.json` has `status == "ok"`.
2. **Stage 1 Full GPU Execution (`/experiment-orchestrator`):**
   - Run the complete Stage 1 model pool + 4-axis ablations across folds `1–3` and 5 seeds on Runpod, execute full stitched `2021–2023` OOS evaluation (`scripts/run_stage1_oos_eval.py`), and lock Stage 1 results table (`scripts/compare_runs.py`).
3. **Sprint 5 — Stage 2 Conformal Portfolio SOCP & LoRA (gated on Stage 1 completion):**
   - Calibrator ladder `Cal-0..Cal-5` (`Exo-ACI`), portfolio ladder `Port-0..Port-5` (Trajectory Funnel + differentiable factor `SOCP` + Charbonnier turnover + Downside Leverage Dial), `LoRA` adapters ($r \in \{0, 2, 4, 8\}$) trained on `Val-2`, Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtesting (`Sharpe`, `Sortino`, `MaxDD`, `CVaR`).

## 3. Ready-to-Use Prompt for Sprint 4 (Stage 1 Completion)

> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 4 (Stage 1 Completion: Econometric CLI, 4-Axis Ablations, `bag_embs` Throughput Fix & Matrix Runner)**.
>
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`.
> 2. Run the baseline audit (`uv run --with ruff ruff check src/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/ | head -n 60`, `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`, and `uv run pytest -q --tb=short`).
> 3. Ground all Stage 1 completion deliverables against `Articles/text/Диплом_v2.md` (§5.1.3 Table 5.1 & §5.2.2 Table 5.2), `Articles/text/Драфт_отчета_v6.md` (§3–5), `pdf-rag` MCP, and `.agent/skills/05-remote-experiments/references/metrics-contract.md`:
>    - **Econometric Baselines CLI Runner:** `scripts/run_stage1_econometric.py` wrapping `QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, and `CAViaRASBaseline` (`src/models/baselines_econometric.py`) on `stage1_panel_{ticker_set}_fold{f}.npz`, saving `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, and deterministic `artifacts/runs/<run_id>/summary.json` compatible with `scripts/run_stage1_oos_eval.py` and `scripts/compare_runs.py`.
>    - **Stage 1 Ablation Axes 1–3:** `M2` (early concatenation of `17D` text with numeric features in `TimeXerQR`), `T1` (naive daily `FinBERT` mean-pooling over `bag_mask`), `N1` (`Softplus` quantile increments from $\tau_1=0.005$), and `N2` (inference-only isotonic `PAVA` projection), exposed via Hydra config/flags without breaking existing `M0/M1/M3`, `TimeXer-Late`, or `Time-MMD` models.
>    - **Stage 1 Ablation Axis 4:** `D1` (recursive $h=1 \to 10$ decoding vs. direct `D2`) and `C1` (static `Split-CQR` fitted once on `Val-2` vs. `C0` raw and `C2` $h$-lagged asymmetric `CQR + ACI`), wired cleanly into `src/evaluation/` and `scripts/run_stage1_oos_eval.py`.
>    - **Multimodal `bag_embs` Memory/Throughput Optimization & Resume-Safe Matrix Driver:** eliminate the ~4.6 GB/batch dense `[B, N, L, M, 768]` `/dev/shm` bottleneck observed on Runpod (`ITERATION EXP`) via indexed/unique non-empty `(date, ticker)` lookup and/or compact `fp16` storage/transfer (preserving exact mathematical equivalence with `GatedAttentionMILTextEncoder` and keeping existing caches loadable), plus a resume-safe Stage 1 matrix driver for `/experiment-orchestrator` covering all Table 5.1 models, Table 5.2 ablations, folds `1–3`, and 5 seeds (`42, 123, 456, 789, 2024`).
> 4. Explicitly keep **Stage 2 (`SOCP` + `LoRA` + portfolio backtesting)** out of Sprint 4 scope (deferred to **Sprint 5** until Stage 1 is 100% finished).
> 5. Slice the work into 4 strictly disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s (zero local heavy training; 1-batch synthetic smoke tests only), then output Neon worker launch prompts.

## 4. Deferred Prompt Template for Sprint 5 (Stage 2 Conformal Portfolio SOCP & LoRA)

> *(Run only after Sprint 4 and the full Stage 1 Runpod experimental matrix are completed.)*
> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 5 (Stage 2 Conformal Portfolio SOCP & LoRA)**.
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and the Sprint 4 ADR (`ADR-005`).
> 2. Run the baseline audit (`ruff`, `mypy`, `pytest -m smoke`, full `pytest`).
> 3. Ground Stage 2 `Cal-0..Cal-5`, `Port-0..Port-5`, Trajectory Funnel, differentiable `SOCP` portfolio optimization layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$), Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtesting against `Articles/text/Драфт_отчета_v6.md` (§6–7), `Articles/text/Диплом_v2.md` (§5.3), and `pdf-rag` MCP.
> 4. Slice the work into 3–4 disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s.
