# Next Step — Sprint 3 Handoff

**Updated:** 2026-12-01  
**Completed Sprint:** Sprint 2 (Stage 1 Calibration, Scoring, Econometric Backtesting, Baselines & Training Wiring)  
**Related ADR:** `docs/adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md`

## 1. Completed in Sprint 2
- `t1-asymmetric-cqr-aci`: Implemented per-ticker, fold-isolated, $h$-lagged asymmetric `CQR + Online ACI` ($M=250$, non-parametric finite-sample quantiles, zero `norm.ppf`) and left-tail $\hat{\eta}^{\text{left}}$ translation to `ES_cal` in `src/evaluation/asymmetric_cqr_aci.py` (`7` smoke tests).
- `t2-stage1-scoring-and-backtesting`: Implemented `trapezoidal_es`, `trapezoidal_crps`, `weighted_quantile_loss`, `winkler_interval_score`, `patton_fz0_loss`, and `evaluate_stage1_scores` in `src/evaluation/stage1_scoring.py`, plus `LR_uc`, `LR_cc`, `DQ_OOS`, `non_overlapping_hmp_test` (`wilson_hmp`), `acerbi_szekely_z2`, `panel_diebold_mariano`, `panel_giacomini_white` (`newey_west_hac_var`), `holm_bonferroni`, and `model_confidence_set` in `src/evaluation/econometric_tests.py` (`5` smoke tests).
- `t3-stage1-baselines`: Implemented `QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, `CAViaRASBaseline` in `src/models/baselines_econometric.py`, plus `DLinearQR`, `PatchTSTQR`, `iTransformerQR`, and `TimeMMDLateFusionWrapper` (`DLinear-QR+Time-MMD`, `PatchTST-QR+Time-MMD`, `TimeXer-Late`) in `src/models/baselines_neural.py` (`12` smoke tests).
- `t4-stage1-training-wiring`: Wired `build_model`, `build_text_encoder`, `build_stage1_loss`, `train_stage1_epoch`, `evaluate_stage1_panel`, and `run_stage1_training` in `src/training/train.py`, fixed legacy P0 bugs, updated `configs/train/default.yaml`, and added 6 Stage 1 baseline model configs (`16` smoke tests).
- **Verification:** `ruff: pass | mypy: pass (8 files) | smoke-test: 62 passed | full pytest: 136 passed`

## 2. Remaining Backlog (Delta for Sprint 3)
- [ ] **Stage 1 Data Builder & FinBERT Cache CLI:** Connect real FNSPID OHLCV + `SPY`/`VIX` + fold-isolated FinBERT (`layer11` / `9-12`) news bag pre-caching (`_fold{f}`, `16:00 America/New_York`) into `SynchronizedPanelDataset` for Runner execution (`agent-handoff/`).
- [ ] **Stage 1 End-to-End Evaluation & Statistical Comparison Runner Script:** Wire expanding Walk-Forward OOS stitching (`2021-2023`), `calibrate_panel_asymmetric_cqr_aci` (`Val-2 -> Test`), `evaluate_stage1_scores`, and `econometric_tests` (`LR_uc`, `LR_cc`, `DQ_OOS`, `Z2`, `DM/GW HAC`, `Holm`, `MCS`) for comparing all Stage 1 models + econometric baselines.
- [ ] **Stage 2 Conformal Portfolio SOCP & LoRA (if scope includes Stage 2):** Check user/supervisor priorities in `Articles/text/Драфт_отчета_v6.md` & `Articles/text/Диплом_v2.md` §5.3 before slicing Sprint 3.

## 3. Ready-to-Use Prompt for Next Iteration

> Run `/sprint-orchestrator` in **Mode A (Plan & Split)** for **Sprint 3**.
> 1. Read `docs/STATE.md`, `docs/NEXT_STEP.md`, and `docs/adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md`.
> 2. Run the baseline audit (`uv run --with ruff ruff check src/ tests/ | head -n 60`, `uv run --with mypy mypy --ignore-missing-imports src/ | head -n 60`, `uv run pytest -o "markers=smoke" -m smoke -q --tb=short`, and `uv run pytest -q --tb=short`).
> 3. Ground Stage 1 panel cache construction (`FNSPID` + `SPY`/`VIX` + `_fold{f}` FinBERT hidden-state bags), OOS 2021–2023 stitched statistical evaluation, and/or Stage 2 SOCP + `LoRA` requirements against `Articles/text/Диплом_v2.md` (§5.1–5.3) and `pdf-rag` MCP.
> 4. Slice the work into 3–4 disjoint tasks in `docs/sprint-plan.json` with strict `allowed_paths`, `forbidden_paths`, and exact `interface_contract`s, then output Neon worker launch prompts.
