# Project State — DecisionForecast

**Updated:** 2026-12-02  
**Scope:** Multimodal distributional financial forecasting (Stage 1: `L=96`, `P=16`, `S=8`, `H=10`, `Q=15`, `N=61` NYSE tickers — all Table 5.1 models & Table 5.2 4-axis ablations code-complete and matrix-ready; Stage 2: conformal portfolio SOCP + LoRA, Sprint 5 after full Stage 1 execution) on FNSPID (`uv`, Python >= 3.11, PyTorch, Hydra, MLflow).  
**Active ADRs:** `docs/adr/ADR-000-pipeline-setup.md`, `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`, `docs/adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md`, `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`, `docs/adr/ADR-005-stage1-completion-ablations-and-indexed-text-bags.md`

## 1. Infrastructure & Tooling Status
- **Agentic Pipeline:** Active (`.agentignore`, `.agents/skills/{sprint-orchestrator,worker-task,experiment-orchestrator}`, `.agent/skills/{00..05}`, `docs/sprint-plan.json`).
- **Literature Grounding MCP:** `scripts/pdf_rag_mcp.py` active and connected (`104` indexed PDFs in `Articles/`).
- **Experiment Harness:** `scripts/compare_runs.py`, `scripts/run_stage1_matrix.py`, `src/utils/run_summary.py`, and `.agent/skills/05-remote-experiments/references/metrics-contract.md` active for `artifacts/runs/<run_id>/summary.json`.
- **Static Checks & Tests:** `pytest` in `.venv` (`202 passed`, including `128` `@pytest.mark.smoke` tests after Sprint 4); `ruff` and `mypy` invoked via `uv run --with ruff` / `uv run --with mypy --ignore-missing-imports`.

## 2. Module Inventory (`src/`, `scripts/`, `configs/`)
- **`configs/`:** `config.yaml`, `train/default.yaml`, `data/{fnspid_stage1,fnspid_dual_ts}.yaml`, `model/{timexer_qr,timexer_qr_m2,timexer_qr_d1,timexer_late,dlinear_qr,patchtst_qr,itransformer_qr,dlinear_qr_timemmd,patchtst_qr_timemmd}.yaml`.
- **`src/features/`:** `orthogonal_basis.py` (`endo [T, 3]`, `exo_tech [T, 12]`, `exo_macro [T, 7]` for `SPY`/`VIX`; zero `TreeSHAP`/`rFFT`), `technical.py`.
- **`src/data/`:** `stage1_cache.py` (causal SPY-calendar OHLCV/macro `.npz` + lazy `FinBERT` `_fold{f}` bags), `indexed_text_bags.py` (`IndexedTextBagStore` eliminating ~4.6 GB/batch `/dev/shm` pressure via unique slot lookup + `fp16`), `panel_dataset.py` (`SynchronizedPanelDataset` supporting `dense` and `indexed` modes), `selective_norm.py`, `walk_forward.py` (`purge=9, embargo=14`), `news_binding.py` & `text_series.py` (`16:00 America/New_York`), `dataset.py`, `collate.py`, `embeddings.py`, `text_compact.py`, `paths.py`.
- **`src/models/`:** `timexer_qr.py` (`TimeXerQR` `M0`/`M1`/`M2`/`M3`, `pava_isotonic_projection`, `monotonicity_mode` `N0–N3`, `decoding_mode` `direct`/`recursive` `D1`), `text_mil.py` (`FinBERTLayerMixer`, `GatedAttentionMILTextEncoder` `T2`, `NaiveMeanTextEncoder` `T1`), `quantile_losses.py` (`STAGE1_QUANTILES` `Q=15`, `Stage1QuantileHuberLoss`), `baselines_econometric.py` (`QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, `CAViaRASBaseline`), `baselines_neural.py` (`DLinearQR`, `PatchTSTQR`, `iTransformerQR`, `TimeMMDLateFusionWrapper`), `heads.py`, `outputs.py`, `fusion.py`, `ablate.py`.
- **`src/evaluation/`:** `asymmetric_cqr_aci.py` (`CALIBRATION_MODES`, `C0` raw passthrough, `C1` static `Split-CQR`, `C2` $h$-lagged asymmetric `CQR + ACI`), `stage1_scoring.py`, `econometric_tests.py`, `oos_pipeline.py` (`FoldPredictions`, `stitch_calibrated_oos_folds`, `audit_stitched_oos_model`, `compare_stitched_oos_models`, `run_oos_evaluation_and_emit_summary`), `metrics.py`, `conformal.py`, `garch_baseline.py`, `plot_inference.py`.
- **`src/training/`:** `train.py` (all neural Stage 1 variants & ablations, indexed text-bag default, `val2_predictions.pt`, deterministic `summary.json`), `econometric_runner.py` (`predict_econometric_split`, `run_stage1_econometric_fold`).
- **`src/utils/`:** `run_summary.py`.
- **`scripts/`:** `prepare_stage1_cache.py`, `run_stage1_econometric.py`, `run_stage1_matrix.py`, `run_stage1_oos_eval.py`, `compare_runs.py`.
- **`archive/`:** `legacy_candidates_2026-11-21/` (109 Group A items) and `legacy_sprint1/` (35 Group B & coupled legacy items).
- **`tests/`:** `202` tests total (`128` `@pytest.mark.smoke` tests across 16 smoke suites).

## 3. Verified Invariants (Sprints 1–4)
- Zero `TreeSHAP` and zero `rFFT`; `SPY`/`VIX` excluded from per-window `Selective RevIN`.
- Strict causality across features, news bags (`16:00 ET`, `_fold{f}` caches), econometric rolling fits, and fold-isolated `Val-2` calibration (`C0`/`C1`/`C2`) before chronological `2021–2023` OOS stitching.
- `IndexedTextBagStore` omits dense `bag_embs` from `DataLoader` batches by default while matching dense `T1`/`T2` encoders within `atol=1e-5` (`fp32`) / `atol=1e-2` (`fp16`) and preserving end-to-end gradients.
- Every neural/econometric/OOS-eval run atomically emits RFC-8259 `artifacts/runs/<run_id>/summary.json` parsed by `scripts/compare_runs.py`.
- No full training locally; all verification runs on synthetic 1-batch/tmp inputs via `uv run`.

## 4. Backlog (Remote GPU Execution -> Sprint 5)
- [ ] **Remote GPU Execution (Full Stage 1 Matrix via `/experiment-orchestrator`):** Run all Table 5.1 models (`econometric` + `core`) and Table 5.2 ablations via `scripts/run_stage1_matrix.py` across folds `1–3` and seeds `{42, 123, 456, 789, 2024}`, execute stitched OOS `2021–2023` audit (`scripts/run_stage1_oos_eval.py`), and lock Stage 1 results table (`scripts/compare_runs.py`).
- [ ] **Sprint 5 — Stage 2 Conformal Portfolio SOCP & LoRA (gated on Stage 1 completion):** `Cal-0..Cal-5`, `Port-0..Port-5`, Trajectory Funnel, differentiable `SOCP` portfolio layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$) on `Val-2`, Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtest.
