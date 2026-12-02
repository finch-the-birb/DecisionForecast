# Project State — DecisionForecast

**Updated:** 2026-12-02  
**Scope:** Multimodal distributional financial forecasting (Stage 1: `L=96`, `P=16`, `S=8`, `H=10`, `Q=15`, `N=61` NYSE tickers — core/cache/OOS-eval ready, full ablations & econometric CLI in Sprint 4; Stage 2: conformal portfolio SOCP + LoRA, Sprint 5 after full Stage 1 completion) on FNSPID (`uv`, Python >= 3.11, PyTorch, Hydra, MLflow).  
**Active ADRs:** `docs/adr/ADR-000-pipeline-setup.md`, `docs/adr/ADR-002-stage1-core-and-legacy-cleanup.md`, `docs/adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md`, `docs/adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md`

## 1. Infrastructure & Tooling Status
- **Agentic Pipeline:** Active (`.agentignore`, `.agents/skills/{sprint-orchestrator,worker-task,experiment-orchestrator}`, `.agent/skills/{00..05}`, `docs/sprint-plan.json`).
- **Literature Grounding MCP:** `scripts/pdf_rag_mcp.py` active and connected (`104` indexed PDFs in `Articles/`).
- **Experiment Harness:** `scripts/compare_runs.py`, `src/utils/run_summary.py`, and `.agent/skills/05-remote-experiments/references/metrics-contract.md` active for `artifacts/runs/<run_id>/summary.json`.
- **Static Checks & Tests:** `pytest` in `.venv` (`158 passed`, including `84` `@pytest.mark.smoke` tests after Sprint 3); `ruff` and `mypy` invoked via `uv run --with ruff` / `uv run --with mypy --ignore-missing-imports`.

## 2. Module Inventory (`src/`, `scripts/`, `configs/`)
- **`configs/`:** `config.yaml` (defaults: `fnspid_stage1`, `timexer_qr`, `default`), `train/default.yaml` (`val_metric: wql`, `calibration: {alpha: 0.10, gamma: 0.005, window_size: 250}`), `data/{fnspid_stage1,fnspid_dual_ts}.yaml`, `model/{timexer_qr,timexer_late,dlinear_qr,patchtst_qr,itransformer_qr,dlinear_qr_timemmd,patchtst_qr_timemmd}.yaml`.
- **`src/features/`:** `orthogonal_basis.py` (`endo [T, 3]`, `exo_tech [T, 12]`, `exo_macro [T, 7]` for `SPY`/`VIX`; zero `TreeSHAP`/`rFFT`), `technical.py`.
- **`src/data/`:** `stage1_cache.py` (causal SPY-calendar OHLCV/macro panel `.npz` builder + lazy `FinBERT` `layer11`/`scalar_mix` `_fold{f}` bag cache), `panel_dataset.py` (`SynchronizedPanelDataset` with optional `bag_embs`/`bag_mask`/`msg_count`), `selective_norm.py`, `walk_forward.py` (`purge=9, embargo=14`), `news_binding.py` & `text_series.py` (`16:00 America/New_York`), `dataset.py`, `collate.py`, `embeddings.py`, `text_compact.py`, `paths.py`.
- **`src/models/`:** `timexer_qr.py` (`TimeXerQR` `M0`/`M1`/`M3`), `text_mil.py` (`FinBERTLayerMixer`, `GatedAttentionMILTextEncoder`), `quantile_losses.py` (`STAGE1_QUANTILES` `Q=15`, `Stage1QuantileHuberLoss`), `baselines_econometric.py` (`QRRidgeBaseline`, `GJRGARCHSkewTBaseline`, `CAViaRASBaseline`), `baselines_neural.py` (`DLinearQR`, `PatchTSTQR`, `iTransformerQR`, `TimeMMDLateFusionWrapper`), `heads.py`, `outputs.py`, `fusion.py`, `ablate.py`.
- **`src/evaluation/`:** `asymmetric_cqr_aci.py` (per-ticker, fold-isolated, $h$-lagged asymmetric `CQR + ACI`, $M=250$), `stage1_scoring.py` (`trapezoidal_es`, `trapezoidal_crps`, `weighted_quantile_loss`, `winkler_interval_score`, `patton_fz0_loss`), `econometric_tests.py` (`kupiec_lr_uc`, `christoffersen_lr_cc`, `dynamic_quantile_oos_test`, `non_overlapping_hmp_test`, left-tail `acerbi_szekely_z2`, `panel_diebold_mariano`, `panel_giacomini_white`, `holm_bonferroni`, `model_confidence_set`), `oos_pipeline.py` (`FoldPredictions`, `stitch_calibrated_oos_folds`, `audit_stitched_oos_model`, `compare_stitched_oos_models`, `run_oos_evaluation_and_emit_summary`), `metrics.py`, `conformal.py`, `garch_baseline.py`, `plot_inference.py`.
- **`src/training/`:** `train.py` (`build_stage1_panel_loaders` with `_fold{f}` text-bag loading, `run_stage1_training` saving `val2_predictions.pt`, `test_predictions.pt`, `calibrated_predictions.pt`, and deterministic `summary.json`).
- **`src/utils/`:** `run_summary.py` (`VALID_STATUSES`, `resolve_git_sha`, `sanitize_flat_metrics`, `classify_exception_status`, `write_run_summary`).
- **`scripts/`:** `prepare_stage1_cache.py`, `run_stage1_oos_eval.py`, `compare_runs.py`.
- **`archive/`:** `legacy_candidates_2026-11-21/` (109 Group A items) and `legacy_sprint1/` (35 Group B & coupled legacy items).
- **`tests/`:** `158` tests total (`84` `@pytest.mark.smoke` tests across 12 Stage 1 smoke suites).

## 3. Verified Invariants (Sprints 1–3)
- Zero `TreeSHAP` and zero `rFFT`; `SPY`/`VIX` excluded from per-window `Selective RevIN`.
- Strict causality: future perturbations do not alter features, `Selective RevIN`, news bags (`16:00 ET`, `_fold{f}` caches), or fold-isolated $h$-lagged `Val-2` `CQR + ACI` calibration before chronological OOS stitching (`2021–2023`).
- Eval-only Chernozhukov sorting; Patton $\mathcal{L}_{\text{FZ0}}$ differences zero-degree homogeneous; $Z_2$ strictly left-tail-only.
- Every training/OOS-eval run atomically emits RFC-8259 `artifacts/runs/<run_id>/summary.json` (`ok`/`failed`/`oom`/`nan_detected`) parsed by `scripts/compare_runs.py`.
- No full training locally; all verification runs on synthetic 1-batch/tmp inputs via `uv run`.

## 4. Backlog (Sprint 4+)
- [ ] **Sprint 4 — Stage 1 Completion & Multimodal Throughput Optimization:** Econometric baselines CLI runner (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`), missing Stage 1 4-axis ablations (`M2`, `T1`, `N1`, `N2`, `D1`, `C1`), `bag_embs` memory/throughput optimization (eliminate ~4.6 GB/batch `/dev/shm` bottleneck found in Runpod `ITERATION EXP`), and resume-safe Stage 1 matrix driver.
- [ ] **Remote GPU Execution (Full Stage 1 Matrix via `/experiment-orchestrator`):** Run all Table 5.1 models and Table 5.2 ablations across folds `1–3` and 5 seeds (`42, 123, 456, 789, 2024`), run stitched OOS `2021–2023` audit (`scripts/run_stage1_oos_eval.py`), and aggregate via `scripts/compare_runs.py`.
- [ ] **Sprint 5 — Stage 2 Conformal Portfolio SOCP & LoRA (gated on Stage 1 completion):** `Cal-0..Cal-5`, `Port-0..Port-5`, Trajectory Funnel, differentiable `SOCP` portfolio layer, `LoRA` adapters ($r \in \{0, 2, 4, 8\}$) on `Val-2`, Stage 2 baselines (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`), and fixed-calendar portfolio backtest.
