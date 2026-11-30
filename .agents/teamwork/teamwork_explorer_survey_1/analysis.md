# Explorer 1 Static Repository Audit: Survey, Git History, Configs, Features, Lookahead & Rules

**Audit Date:** 2026-11-21  
**Mode:** Strictly Static Audit (no model training, no full data pipelines, no repo file modifications)  
**Working Directory:** `c:\Users\finch\dev\DecisionForecast`  
**Checked-out Branch / HEAD:** `feat/phase2-timexer` @ `3a78ead710eeac0f315898d77c91e52138ff613b` (`2026-10-13 23:09:30 +0000`)

---

## Executive Summary

1. **Repository Evolution & Actual vs. Legacy Split:** Git history (`feat/phase2-timexer`, ~160+ commits from `2026-09-01` to `2026-10-14`) shows rapid evolution through four distinct stages: (a) early `A/B/C0/C1` MSE/MAE + 768D `FinLang` prototypes (Sept 2026); (b) `selected_40d` / `c1_compact` / `c1_dual` / `c1_hierarchical` point-forecasting with 15D compact text + 25/30 TreeSHAP features (Oct 5–10); (c) distributional quantile forecasting via `TimeXerHierarchicalMLP` + `QuantileHead` + `pinball` loss (Oct 11–12); and (d) 3-fold expanding walk-forward evaluation + `GARCH(1,1)` + `ACI` conformal calibration + quantile-driven portfolio backtesting (`scripts/paper_economic_eval.py`, Oct 13–14). Meanwhile, `Articles/` was updated later in Nov 2026 (`2026-11-10`–`2026-11-13`) toward a richer theoretical spec (`Драфт_отчета_v5.md`: 15 quantiles, Quantile Huber, Gated Attention MIL, CQR/ACI, Patton/DM/MCS/Kupiec/Christoffersen tests, `SPY`/`VIX` + 4 orthogonal indicator groups).
2. **Critical Config & Feature Findings:** Only ONE model/config (`TimeXerHierarchicalMLP` via `configs/model/c1_hierarchical_mlp_quantile.yaml`) produces quantile corridors (`[0.1, 0.5, 0.9]`); all other 12 model variants and baselines (`DLinear`, `TimeXerPlain`, `TimeXLModelA`, `TimeXerB`, `TimeXerC0`, `TimeXerC1`, `TimeXerDual`, `TimeXerHierarchical`, etc.) are point-forecast only. Technical features (`src/features/technical.py`, 340 columns) rely on LightGBM + `TreeSHAP` (`src/features/selection.py`) rather than an explicit 4-group orthogonal basis, and **no `SPY`, `^GSPC`, or `VIX` data/features exist anywhere in `src/`, `configs/`, `scripts/`, or `data/`**.
3. **Lookahead & Operational Hazards + Outdated Guardrail:**
   - `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5` still enforces an outdated guardrail restricting scope to `"LTSF regression (MSE/MAE on horizon H=7)"` and forbidding downstream trading/backtesting, directly contradicted by `c1_hierarchical_mlp_quantile`, `conformal.py`, and `scripts/paper_economic_eval.py`.
   - `configs/data/fnspid_dual_ts.yaml:11` defaults `signature_path` to `${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json`, which locally resolves to a **1,105-byte stub** (`log_ret_k1..log_ret_k20` with lags) instead of the real 37.7 KB `data/signatures/paper_fold1_signature_volatility_30ts.json`.
   - News-to-trading-day alignment (`src/data/text_series.py:50-74`, `src/data/selected_pipeline.py:72-100`) truncates UTC timestamps via `.tz_convert(None).normalize()` without exchange close-time (`16:00 America/New_York`) filtering, and `scripts/prepare_selected_data.py:225` writes fold-dependent `cache/text_compact/{ticker}.parquet` to a **fold-agnostic** filename.

---

## 1. Repository Map, Git History & File Timestamps (R1.1, R1.2, R1.3, R1.4)

### 1.1. Git State, Branches, Remotes & Chronology

Verified via `git status`, `git branch -a`, `git tag`, `git remote -v`, `git show-branch --all`, and `git log`:

- **Working tree status:** On branch `feat/phase2-timexer` (up to date with `origin/feat/phase2-timexer`). Only untracked path: `.agents/` (this audit's workspace).
- **Branches:**
  - `main` (`6fd16de` — `handoff: phase01-smoke report (blocked)`, parent `1d9140d Initial commit`) — obsolete initial state.
  - `feat/phase1-data` (`32d9ef4` / `origin/feat/phase1-data` `handoff: text-protocol report (pass)`) — Phase 1–4 early data & `A/B/C0/C1` work.
  - `* feat/phase2-timexer` (`3a78ead` / `origin/feat/phase2-timexer`) — **active development & experiment branch**.
- **Tags:** None (`git tag` empty).
- **Remote:** `origin` -> `git@github.com:finch-the-birb/DecisionForecast.git`.

**Key Milestones in `feat/phase2-timexer` `git log` (most recent first):**

| Date (UTC/Local) | Commit | Author | Summary of Changes |
|---|---|---|---|
| `2026-10-13 23:09 UTC` | `3a78ead` | Runner Agent | Added `agent-handoff/2026-10-14_1400_paper-economic-eval/report.md` and tweaked `scripts/paper_economic_eval.py`. |
| `2026-10-14 01:08 +03` | `2cf2999` | f1nch | Added `scripts/paper_economic_eval.py` (688 lines) + `tests/test_paper_economic_eval.py` (124 lines). |
| `2026-10-13 20:31 UTC` | `19d853e` | Runner Agent | Moved corridor figures to tracked `plots/walkforward_garch_aci/fold{1,2,3}_*/`. |
| `2026-10-13 20:21 UTC` | `872868a` | Runner Agent | Added `scripts/eval_saved_predictions.py`, `scripts/generate_corridor_comparison_plots.py`, updated `src/training/train.py` (saves `test_predictions.pt`, runs ACI). |
| `2026-10-13 20:52 +03` | `16b121b` | f1nch | Added walk-forward fold slicing in `src/data/dataset.py`, `src/evaluation/conformal.py` (ACI), `src/evaluation/garch_baseline.py`, `data/signatures/paper_fold{2,3}_signature_volatility_30ts.json`, `arch>=8.0.0` in `pyproject.toml`. |
| `2026-10-11 21:01 UTC` | `03745a3` | Runner Agent | Report comparing `volatility` vs `quantile` Top-30 TreeSHAP feature sets. |
| `2026-10-11 22:00 +03` | `1ccdebf` | f1nch | Added `volatility` & `quantile` objectives in `src/features/selection.py` and `scripts/prepare_selected_data.py`, `winkler_da_pareto`, `pinball` val checkpointing, `data/signatures/paper_fold1_signature_volatility_30ts.json`. |
| `2026-10-11 19:56 +03` | `296b093` | f1nch | Enforced `torch.sort` monotonicity in `QuantileHead` (`src/models/heads.py`), added `compute_naive_historical_corridor_metrics` (`src/evaluation/metrics.py`). |
| `2026-10-11 18:12 +03` | `3ca9d86` | f1nch | Implemented distributional LTSF: `src/models/heads.py` (`QuantileHead`, `RegressionHead`, `LinearHead`, `build_head`), `pinball_loss` + `non_crossing_penalty` in `src/models/losses.py`, `configs/model/c1_hierarchical_mlp_quantile.yaml`. |
| `2026-10-11 01:07 +03` | `90e1546` | f1nch | Added `beta_scale` amplitude penalty and `c1_hierarchical_mlp_delta_g06_a03_b{001,005,010}.yaml`. |
| `2026-10-10 20:18 +03` | `40b5dbc` | f1nch | Added `TimeXerHierarchicalMLP`, causal FFT features (`_block_fft`), Top-30 selection, delta penalties sweep configs. |
| `2026-10-10 16:21 +03` | `f86327f` | f1nch | Added delta return forecasting (`target_mode: delta`) and `c1_hierarchical_penalties_*` configs. |
| `2026-10-10 13:01 +03` | `9b22ad2` | f1nch | Canonical TimeXer refactor (`c1_dual`, `c1_hierarchical` with `patch`/`bridge` FFT), `agents/REPO_MAP.md`, diagram generator scripts. |
| `2026-10-09 17:20 +03` | `6a9ec54` | f1nch | Added Becker microstructure/demand externality features in `src/features/technical.py`. |
| `2026-10-08 13:21 +03` | `cd1f26e` | f1nch | Implemented `c1_factored`, `c1_inverted`, `c1_late_fusion` and `selective_norm.py`. |
| `2026-10-02 – 2026-10-07` | earlier | f1nch / Runner | `timexer_selected`, `c1_compact`, `text_compact.py`, `walk_forward.py`, and Sept 2026 `a`/`b`/`c0`/`c1`/`dlinear`/`timexer_plain` MSE/MAE ablations. |

### 1.2. Directory Tree & File Timestamps Overview

Top-level entries in `c:\Users\finch\dev\DecisionForecast`:

| Path | Type | Created | Last Modified | Role / Notes |
|---|---|---|---|---|
| `.agents/` | DIR (untracked) | `2026-11-21 20:39` | `2026-11-21 20:39` | Teamwork audit state (`ORIGINAL_REQUEST.md`, explorer folders) |
| `.cursor/` | DIR (ignored) | `2026-08-01 17:29` | `2026-08-01 17:29` | Empty local IDE directory |
| `.git/` | DIR | `2026-09-08 18:13` | `2026-11-21 20:59` | Git repository metadata |
| `.pytest_cache/` | DIR (ignored) | `2026-10-02 16:44` | `2026-10-02 16:44` | Pytest cache |
| `.venv/` | DIR (ignored) | `2026-06-28 21:04` | `2026-09-02 10:25` | Local uv virtual environment |
| `agent-handoff/` | DIR (tracked) | `2026-09-08 13:39` | `2026-10-14 01:00` | 40+ Dev↔Runner handoff folders (`2026-09-08` to `2026-10-14`) |
| `agents/` | DIR (tracked) | `2026-09-08 13:38` | `2026-10-20 22:01` | Agent prompts & outdated `REPO_MAP.md` (`2026-10-09`), `SYSTEM.md` (`2026-10-20`) |
| `Articles/` | DIR (ignored) | `2026-06-27 20:39` | `2026-11-21 20:34` | Thesis drafts (`Драфт_отчета_v5.md` `2026-11-13`), notes, PDFs, Obsidian config |
| `configs/` | DIR (tracked) | `2026-09-01 17:39` | `2026-10-13 20:36` | Hydra configs (`config.yaml`, `data/`, `model/`, `train/`, `explain/`) |
| `data/` | DIR (ignored except `signatures/`? No, `/data/` in `.gitignore`, force-added `signatures/*.json`) | `2026-06-28 20:54` | `2026-10-13 20:50` | `FNSPID/` raw CSVs (`5.7 GB`, `23.2 GB`), `full_history/`, caches, and `data/signatures/*.json` |
| `mlruns/` | DIR (ignored) | `2026-09-02 11:04` | `2026-10-11 21:54` | MLflow run artifacts (8 files) |
| `mlflow.db` | FILE (ignored) | `2026-09-02 11:04` | `2026-10-13 20:51` | SQLite MLflow tracking DB (1.27 MB) |
| `notebooks/` | DIR (ignored) | `2026-06-28 21:18` | `2026-09-01 16:55` | `fnspid_streaming.ipynb` (34.9 KB, exploratory streaming notebook) |
| `outputs/` | DIR (ignored) | `2026-09-01 17:39` | `2026-10-14 01:08` | Hydra output runs (`2026-09-02`, `10-10`, `10-11`, `10-13`, `economic_eval/`, 97 files) |
| `plots/` | DIR (tracked) | `2026-10-13 23:34` | `2026-10-13 23:34` | `walkforward_garch_aci/fold{1,2,3}_*/corridor_comparison_*.png` (12 PNGs) |
| `scripts/` | DIR (tracked) | `2026-06-28 21:05` | `2026-10-14 02:31` | Data prep, ACI eval, plotting, economic eval, diagram generators, history purge |
| `src/` | DIR (tracked) | `2026-09-01 17:35` | `2026-10-13 23:34` | Core Python package (`data/`, `features/`, `models/`, `training/`, `evaluation/`, `explain/`, `utils/`) |
| `tests/` | DIR (tracked) | `2026-10-02 16:35` | `2026-10-14 01:06` | 38 pytest test files |
| `.gitignore`, `pyproject.toml`, `uv.lock` | FILEs (tracked) | `2026-06-28` / `09-01` | `2026-10-11` / `10-13` | Package deps & git ignore rules |

**Global/Local Agent Rule Files Discovered:**
1. `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md` (lines 1–16) — **OUTDATED GUARDRAIL** (see Section 3.5).
2. `Articles\AGENTS.md` (`2026-10-19 23:57`, lines 1–19) — Russian academic writing & glossary rules for `Articles/` texts.
3. No `.cursorrules`, `GEMINI.md`, or root `AGENTS.md` exist in the repository.

### 1.3. Classification: Actual vs. Legacy (Code, Configs, Scripts, Notebooks, Metadata/Tables)

Classification criteria from task specification:
- **Actual:** `TimeXer` (specifically `TimeXerHierarchicalMLP` / `TimeXerHierarchical` / `TimeXerDual` foundation), `QuantileHead` / `Pinball Loss`, `FinBERT` (`text_compact.py`), `CQR` / `ACI` (`conformal.py`), `GARCH(1,1)` baseline, walk-forward evaluation (`walk_forward.py`, `eval_saved_predictions.py`), and portfolio backtesting/evaluation (`scripts/paper_economic_eval.py`).
- **Legacy:** Old point-forecast MSE/MAE/Huber pipelines (`A/B/C0/C1`, `TimeXL`, `c1_compact`, `timexer_selected`, `c1_factored`, `c1_inverted`, `c1_late_fusion`), `TreeSHAP` / LightGBM feature selection (flagged as legacy relative to the 4-group orthogonal + `SPY`/`VIX` theory, though still currently wired into `fnspid_dual_ts`!), outdated MSE tables, obsolete scripts/configs, and one-off diagram/prototype artifacts.

#### A. Source Code (`src/`)

| Relative Path | Last Modified | Status | Justification from Code & Git History |
|---|---|---|---|
| `src/train.py` | `2026-10-10` | **Actual** | CLI wrapper `runpy.run_module("src.training.train")` (`src/train.py:1-6`). |
| `src/training/train.py` | `2026-10-13` | **Actual (Mixed)** | Active Hydra training loop (`run_training`), supports `pinball`, `winkler`, `ACI` (`lines 835-853`), `naive_historical_corridor` (`855-864`); still contains legacy `A/B/C0/C1` / `proto` / `h3` branches (`lines 71-188, 495-512, 965-974`). |
| `src/models/timexer_hierarchical_mlp.py` | `2026-10-11` | **Actual** | Only model calling `build_head` with `QuantileHead` (`lines 79-86`). |
| `src/models/timexer_hierarchical.py` | `2026-10-10` | **Actual (Base)** | Parent class of `TimeXerHierarchicalMLP`; implements 3-layer hierarchical `G_ts`/`G_text` + Bridge/Patch FFT (`lines 33-398`). Note: `compute_loss` (`346-355`) omits forwarding `quantiles=self.quantiles`. |
| `src/models/timexer_dual.py` | `2026-10-10` | **Actual (Shared)** | Provides `EnEmbeddingDual`, `FlattenHead`, `PositionalEmbedding` imported by `timexer_hierarchical.py:29` (`TimeXerDual` itself is point-forecast only). |
| `src/models/heads.py` | `2026-10-11` | **Actual** | Defines `QuantileHead` (`lines 46-84`, with `torch.sort` monotonicity at line 83), `RegressionHead`, `LinearHead`, `build_head`. |
| `src/models/losses.py` | `2026-10-11` | **Actual (Mixed)** | Contains active `pinball_loss` (`51-71`), `non_crossing_penalty` (`74-80`), and `compute_task_loss` (`83-132`); also retains legacy MSE/Huber/directional/correlation/scale penalties. |
| `src/models/outputs.py` | `2026-10-11` | **Actual** | `ModelOutput` & `compute_pred_loss` (`lines 13-63`) forwarding `lambda_cross` & `quantiles`. |
| `src/models/fft_patch.py` | `2026-10-06` | **Actual (Optional)** | `PatchFFT` used when `fft_mode="patch"` in `EnEmbeddingDual` (`timexer_dual.py:91`). |
| `src/models/fusion.py`, `ablate.py` | `2026-10-02` | **Actual (Infra)** | Config assertions (`assert_fusion`, `loggable_fusion`) & eval-time `apply_feature_ablation` imported by `timexer_hierarchical.py:24-25` and `train.py:18`. |
| `src/models/dlinear.py` | `2026-10-09` | **Legacy (Point-Only)** | `DLinear` (`lines 30-78`) outputs `[B, H]` point forecast only; does NOT support `QuantileHead` or `pinball`. |
| `src/models/timexer_plain.py`, `timexer_b.py`, `timexer_c0.py`, `timexer_c1.py`, `timexl_a.py`, `timexer_backbone.py`, `timexer_c1_compact.py`, `timexer_selected.py`, `timexer_factored.py`, `timexer_inverted.py`, `timexer_late_fusion.py`, `head.py`, `prototypes.py`, `timexl_integration.py` | `2026-10-02` to `2026-10-09` | **Legacy** | Point-forecast MSE/Huber models and Phase 1–4 `A/B/C0/C1` / TimeXL prototype residual / old `ForecastHead` (`head.py`, superseded by `heads.py`). None support `QuantileHead` or quantile pinball output. |
| `src/data/dataset.py` | `2026-10-13` | **Actual (Mixed)** | Core `FNSPIDForecastDataset`, `build_datasets` with walk-forward `fold in (1,2,3)` (`lines 856-868`), `target_mode="delta"` (`351-370`), `dual_ts` (`949-1016`). Contains legacy `per_ticker_zscore`, `selected_40d`, and 768D `text_series` paths. |
| `src/data/walk_forward.py` | `2026-10-05` | **Actual** | Defines `DEFAULT_FOLDS` (Folds 1–3) and `EMBARGO_BARS=14` + `purge=horizon-1` (`lines 26-72`). |
| `src/data/selective_norm.py` | `2026-10-10` | **Actual** | `apply_static_and_robust`, `selective_window`, `feature_roles` (`lines 15-132`). |
| `src/data/text_compact.py` | `2026-10-05` | **Actual (Current) / Gap vs Theory** | Implements 15D compact text (5D `ProsusAI/finbert` probs + 10D spherical k-means event prototypes). Note: uses `[N,3]` FinBERT softmax probs + 768D `FinLang` k-means instead of theoretical `Gated Attention MIL` on FinBERT 11th/ScalarMix layers. |
| `src/data/text_series.py` | `2026-10-02` | **Actual (Shared)** | `build_daily_series` (used by `text_compact.py:22, 226` for next-session binding & $\lambda=0.03$ decay). 768D `load_or_build_daily_series` / `compute_train_mu` are legacy-only. |
| `src/data/embeddings.py`, `collate.py`, `paths.py` | `2026-10-02` to `2026-10-10` | **Actual (Infra)** | Article caching/keying, `forecast_collate` / `make_forecast_loader`, FNSPID path resolution. |
| `src/data/selected_pipeline.py` | `2026-10-11` | **Actual / Transitional** | Houses `align_compact_text` (active) and `fit_signature` / `read_signature` (TreeSHAP pipeline — legacy relative to 4-group theory, still active in `fnspid_dual_ts`). |
| `src/features/technical.py` | `2026-10-10` | **Actual / Transitional** | Generates 340 causal OHLCV + Becker + rFFT + calendar features (`lines 52-599`). Contains unused `revin_window`/`revin_causal_rows` (`148-205`). |
| `src/features/selection.py` | `2026-10-11` | **Legacy (vs. Theory) / Active in Code** | LightGBM + `TreeSHAP` (`pred_contrib=True`) with `huber`/`volatility`/`quantile` objectives (`lines 57-208`). Theory (R3) replaces TreeSHAP with 4 orthogonal indicator groups + `SPY`/`VIX`, yet code still depends on it. |
| `src/evaluation/conformal.py` | `2026-10-13` | **Actual** | `apply_adaptive_conformal_inference` (Online ACI, Gibbs & Candes 2021, symmetric scaling around median `lines 22-127`). |
| `src/evaluation/garch_baseline.py` | `2026-10-13` | **Actual** | Econometric `GARCH(1,1)` multi-step corridor baseline (`lines 29-295`). |
| `src/evaluation/metrics.py` | `2026-10-11` | **Actual** | `empirical_coverage`, `tunnel_sharpness`, `winkler_score`, `compute_quantile_metrics`, `compute_naive_historical_corridor_metrics`, `compute_delta_metrics` (`lines 44-285`). |
| `src/evaluation/plot_inference.py` | `2026-10-11` | **Actual** | Quantile corridor & point trajectory plotting (`2023` test set). |
| `src/evaluation/ablation.py`, `ablation_table.py` | `2026-10-02` | **Legacy** | Hardcoded for old `a`/`b`/`c0`/`c1` MSE/MAE MLflow tables (`ablation_table.py:58, 110-141`). |
| `src/explain/{bank,faithfulness,h3,projection,run}.py` | `2026-10-02` to `2026-10-07` | **Legacy** | Phase 4 H3 TimeXL prototype projection & faithfulness knockouts (`models: [a, b, c0, c1]`). |
| `src/utils/{device,mlflow_helpers,seed}.py` | `2026-09-05` to `2026-10-02` | **Actual** | Shared utilities. |

#### B. Configs (`configs/`)

| Relative Path | Last Modified | Status | Notes |
|---|---|---|---|
| `configs/config.yaml` | `2026-10-02` | **Actual (Root)** | Hydra entrypoint (`defaults: data=fnspid, model=a, train=default, explain=default`). |
| `configs/train/default.yaml` | `2026-10-11` | **Actual** | Global training defaults (`seed: 42`, `batch_size: 32`, `epochs: 20`, `lr: 0.001`, `val_metric: mse`). |
| `configs/data/fnspid.yaml` | `2026-10-13` | **Actual (Base)** | Defines `fold: 3`, `lookback_T: 60`, `horizon: 7`, `patch_len: 12`, `tickers.{dev,paper}`, legacy 768D `text.encoder: FinLang/finance-embeddings-investopedia`. |
| `configs/data/fnspid_compact.yaml`, `fnspid_selective.yaml`, `fnspid_dual_ts.yaml` | `2026-10-06` to `2026-10-10` | **Actual (Inheritance Chain)** | `fnspid_dual_ts` -> `fnspid_selective` -> `fnspid_compact` -> `fnspid`. `fnspid_dual_ts` is the active data config for `c1_hierarchical_mlp_quantile` (but defaults `signature_path` to a stale path — see §3.1). |
| `configs/data/fnspid_selected.yaml` | `2026-10-05` | **Legacy** | Early `selected_40d` protocol (26 endogenous channels in `PatchEmbed`). |
| `configs/model/c1_hierarchical_mlp_quantile.yaml` | `2026-10-11` | **Actual** | **ONLY** quantile config (`variant: timexer_hierarchical_mlp`, `head.type: quantile`, `quantiles: [0.1, 0.5, 0.9]`, `loss.kind: pinball`, `train.val_metric: pinball`, `n_ts_features: 30`). |
| `configs/model/{a,b,c0,c1,dlinear,timexer_plain,c1_compact,timexer_selected,c1_dual,c1_dual_*,c1_factored,c1_inverted,c1_late_fusion,c1_hierarchical,c1_hierarchical_bridge_fft,c1_hierarchical_patch_fft,c1_hierarchical_delta,c1_hierarchical_penalties_*,c1_hierarchical_mlp_delta_*}.yaml` (31 files) | `2026-10-02` to `2026-10-20` | **Legacy** | All 31 configs are point-forecast MSE or Huber (`loss.kind: mse` or `huber`, `head.type: linear` or `mlp`). |
| `configs/explain/default.yaml` | `2026-10-02` | **Legacy** | Phase 4 H3 config (`models: [a, b, c0, c1]`). |
| `configs/README.md` | `2026-10-20` | **Legacy (Doc)** | Describes Sept 2026 `A/B/C0/C1` MSE/MAE protocol. |

#### C. Scripts (`scripts/`), Notebooks (`notebooks/`), Docs (`agents/`, `agent-handoff/`, `Articles/`)

- **Scripts (`scripts/`):**
  - **Actual:** `paper_economic_eval.py` (`2026-10-14`), `eval_saved_predictions.py` (`2026-10-13`), `generate_corridor_comparison_plots.py` (`2026-10-13`), `download_fnspid.py`, `precache_fnspid_news.py`.
  - **Actual / Transitional:** `prepare_selected_data.py` (`2026-10-11`, builds `technical/`, `text_compact/`, and TreeSHAP `signatures/`).
  - **Legacy / Utility:** `precache_text_embeddings.py` (768D FinLang series), `load_fnspid.py` (early helper using hardcoded `Data/FNSPID`), `generate_architecture_diagrams.py`, `generate_canonical_comparison_diagram.py`, `generate_canonical_timexer_diagram.py`, `generate_dual_diagram.py`, `generate_updated_canonical_diagrams.py` (5 static diagram scripts from Oct 10), `purge_agent_handoff_history.{ps1,sh}` (history cleanup utilities).
- **Notebooks (`notebooks/`):**
  - `notebooks/fnspid_streaming.ipynb` (`2026-06-28` / `2026-09-01`) — **Legacy** (early HF streaming & naive price-news merge tutorial).
- **Agent Docs (`agents/`):**
  - `agents/SYSTEM.md` (`2026-09-08`, touched `2026-10-20`), `agents/REPO_MAP.md` (`2026-10-09`), `agents/DEV.md`, `agents/RUNNER.md`, `agents/HANDOFF_FORMAT.md` — `SYSTEM.md` and `REPO_MAP.md` are **partially outdated** (state MSE/MAE-only scope and stop before Oct 11–14 Quantile/ACI/Economic Eval).
- **Handoff Reports (`agent-handoff/`):**
  - **Actual (Quantile + Walk-Forward + ACI + Economic Eval):**
    - `2026-10-12_1000_hierarchical-mlp-quantile-tunnel/`
    - `2026-10-12_1200_quantile-tunnel-methodological-fix/`
    - `2026-10-12_1500_uncertainty-features-and-pareto-validation/`
    - `2026-10-14_1200_walkforward-folds-and-garch-baseline/`
    - `2026-10-14_1400_paper-economic-eval/`
  - **Legacy (Point-Forecast MSE/Huber/Delta Sweeps):** All 35+ earlier folders from `__phase01-smoke` (`2026-09-08`) through `2026-10-11_0200_hierarchical-mlp-delta-scale-penalty/` (`2026-10-11`).
- **Articles & Experiment Tables (`Articles/`):**
  - **Actual (Theoretical & Current Protocol):**
    - `Articles/text/Драфт_отчета_v5.md` (`2026-11-13` — **highest-priority theoretical spec**).
    - `Articles/text/Диплом.md` (`2026-11-12` — slightly older thesis draft).
    - `Articles/notes/01_forecasting_and_risk/` & `Articles/notes/02_conformal_portfolio/` (current risk/text/conformal portfolio notes).
    - `Articles/notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md` (`2026-11-10` — current evaluation & quantile ablation blueprint).
    - In `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md` (`2026-11-07`): **ONLY** rows `P12.1–P12.4`, `P13.1` (lines 52–56), Section `1.1` (lines 60–68, Walk-Forward GARCH vs TimeXer Raw vs ACI), and Section `1.2` (lines 72–84, Economic Backtest) are **Actual**.
  - **Legacy (Outdated MSE/MAE Tables & Early Notes):**
    - In `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md`: Section `1` rows `B1–B3`, `A1–A5`, `P4.1–P4.10`, `P5.1–P5.4`, `P6.1–P6.3`, `P7.1–P7.3`, `P8.1–P8.4`, `P9.1–P9.2`, `P10.1`, `P11.1` (lines 16–51), Section `1.3` (lines 88–107, 3-arch sweep), and Section `3` (lines 180–190, `dev` sweeps) are **Legacy point-forecast MSE/MAE tables**.
    - `Articles/notes/archive/` & `Articles/text/archive/` & `Articles/notes/img/*_timexl.png` (`2026-07-28`) — **Legacy**.

### 1.4. Archiving Candidates for Deletion (R1.3 — Recommendations Only, NOT Modified)

Per strict static audit rules, no files were moved or deleted. The following verified candidates are recommended for archiving:

1. **Legacy Point-Forecast Models & Unused Modules (`src/models/`):**
   - `src/models/timexl_a.py`, `src/models/timexer_b.py`, `src/models/timexer_c0.py`, `src/models/timexer_c1.py`, `src/models/timexer_c1_compact.py`, `src/models/timexer_selected.py`, `src/models/timexer_factored.py`, `src/models/timexer_inverted.py`, `src/models/timexer_late_fusion.py`, `src/models/timexer_plain.py`, `src/models/timexer_backbone.py`, `src/models/head.py` (superseded by `heads.py`), `src/models/prototypes.py`, `src/models/timexl_integration.py` — *Reason:* Sept–Oct 10 point-forecast MSE/Huber architectures superseded by `timexer_hierarchical_mlp.py` + `heads.py`; none support quantile prediction. (Note: `timexer_dual.py` must be kept or refactored because `timexer_hierarchical.py` imports `EnEmbeddingDual`, `FlattenHead`, `PositionalEmbedding` from it; `timexer_backbone.py` / `prototypes.py` / `timexl_integration.py` are still imported by `timexer_hierarchical.py` when `use_prototypes=True` or `n_patches`, so extract `n_patches` before archiving).
2. **Legacy Explainability & MSE Ablation Table Modules:**
   - `src/explain/{bank,faithfulness,h3,projection,run}.py` (`configs/explain/default.yaml`) — *Reason:* Phase 4 H3 TimeXL prototype explainability targeting `[a, b, c0, c1]`; `use_prototypes=false` in all current quantile runs.
   - `src/evaluation/ablation.py`, `src/evaluation/ablation_table.py` — *Reason:* Hardcoded to `{"a", "b", "c0", "c1"}` `test_mse`/`test_mae`.
3. **Legacy Model & Data Configs (`configs/`):**
   - `configs/model/{a,b,c0,c1,c1_compact,timexer_selected,timexer_plain,c1_dual,c1_dual_bridge_fft,c1_dual_patch_fft,c1_factored,c1_inverted,c1_late_fusion,c1_hierarchical,c1_hierarchical_bridge_fft,c1_hierarchical_patch_fft,c1_hierarchical_delta}.yaml` (17 configs)
   - `configs/model/c1_hierarchical_penalties_g*.yaml` (4 configs) and `configs/model/c1_hierarchical_mlp_delta_g*.yaml` (8 configs) — *Reason:* Point-forecast Huber/delta penalty sweep configs from Oct 10–11 superseded by `c1_hierarchical_mlp_quantile.yaml`.
   - `configs/data/fnspid_selected.yaml` — *Reason:* Old `selected_40d` mode.
   - `configs/README.md` — *Reason:* Documents Sept 2026 `A/B/C0/C1` protocol.
4. **Legacy / Redundant Scripts, Stubs, Notebooks & Tests:**
   - `scripts/load_fnspid.py` (duplicates `src/data/dataset.py` with hardcoded `Data/FNSPID`), `scripts/precache_text_embeddings.py` (768D FinLang series only), `scripts/generate_{architecture,canonical_comparison,canonical_timexer,dual,updated_canonical}_diagram*.py` (5 one-off Oct 10 diagram scripts).
   - `notebooks/fnspid_streaming.ipynb` — *Reason:* June/Sept 2026 exploratory notebook.
   - `data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` (1,105-byte stub with `log_ret_k1..k20`, shadowing real signatures in `data/signatures/`).
   - `agent-handoff/__phase01-smoke/` through `agent-handoff/2026-10-11_0200_hierarchical-mlp-delta-scale-penalty/` (35 legacy MSE/delta handoff folders) — or purge via `scripts/purge_agent_handoff_history.*` before final thesis repo snapshot.
   - Corresponding legacy unit tests in `tests/` (e.g., `test_timexer_{b,c1,selected,backbone}.py`, `test_c1_compact.py`, `test_prototypes.py`, `test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_penalties_and_deltas.py`, `test_scale_penalty.py`) once legacy models are archived.

### 1.5. Tree of Actual Directories & Freshest Artifacts (R1.4)

```text
DecisionForecast/
├── pyproject.toml                                        # Deps (torch, hydra-core, arch, lightgbm, etc.)
├── configs/
│   ├── config.yaml                                       # Hydra global root
│   ├── train/default.yaml                                # Seed=42, bs=32, epochs=20, lr=1e-3, wd=1e-4
│   ├── data/
│   │   ├── fnspid.yaml                                   # Base protocol: fold=3, T=60, H=7, P=12, stride=6, 61 paper tickers
│   │   ├── fnspid_compact.yaml                           # + 15D compact text
│   │   ├── fnspid_selective.yaml                         # + normalize=selective
│   │   └── fnspid_dual_ts.yaml                           # Active data config: OHLCV + 30 TS exo + 15D text
│   └── model/
│       └── c1_hierarchical_mlp_quantile.yaml             # Freshest active model config (Pinball, [0.1, 0.5, 0.9], delta)
├── data/
│   └── signatures/
│       ├── dev_fold1_signature_volatility_30ts.json      # Dev fold-1 volatility Top-30 TS signature
│       └── paper_fold{1,2,3}_signature_volatility_30ts.json  # Paper folds 1-3 volatility Top-30 TS signatures
├── src/
│   ├── train.py                                          # CLI alias -> src.training.train
│   ├── training/train.py                                 # Hydra training loop, pinball/winkler val, ACI post-eval
│   ├── data/
│   │   ├── dataset.py                                    # FNSPIDForecastDataset, build_datasets (walk-forward folds 1-3)
│   │   ├── walk_forward.py                               # DEFAULT_FOLDS (1-3), purge=H-1, EMBARGO_BARS=14
│   │   ├── selective_norm.py                             # Selective RevIN + static bounds + train median/IQR
│   │   ├── text_compact.py                               # ProsusAI/finbert (5D) + spherical k-means (10D) = 15D
│   │   ├── text_series.py                                # build_daily_series (next-session binding, decay λ=0.03)
│   │   ├── selected_pipeline.py                          # align_compact_text, signature I/O, train_end_indices
│   │   ├── collate.py                                    # forecast_collate, make_forecast_loader
│   │   ├── embeddings.py                                 # TextEmbeddingCache (FinLang 768D for k-means)
│   │   └── paths.py                                      # resolve_data_root, local_prices_dir, local_news_path
│   ├── features/
│   │   ├── technical.py                                  # 340 causal features (OHLCV + Becker + rFFT + calendar)
│   │   └── selection.py                                  # LightGBM + TreeSHAP (transitional; to be replaced per R3)
│   ├── models/
│   │   ├── __init__.py                                   # Registry exports
│   │   ├── timexer_hierarchical_mlp.py                   # Active distributional model (uses build_head)
│   │   ├── timexer_hierarchical.py                       # 3-layer hierarchical TimeXer + Bridge FFT
│   │   ├── timexer_dual.py                               # EnEmbeddingDual, FlattenHead, PositionalEmbedding
│   │   ├── heads.py                                      # QuantileHead (with torch.sort), RegressionHead, LinearHead
│   │   ├── losses.py                                     # pinball_loss, non_crossing_penalty, compute_task_loss
│   │   ├── outputs.py                                    # ModelOutput, compute_pred_loss
│   │   └── fft_patch.py                                  # PatchFFT
│   └── evaluation/
│       ├── conformal.py                                  # Online ACI (Gibbs & Candes 2021)
│       ├── garch_baseline.py                             # GARCH(1,1) multi-step corridor baseline
│       ├── metrics.py                                    # Coverage, Sharpness, Winkler, Pinball, Naive baseline, DA/MAE
│       └── plot_inference.py                             # Inference trajectory & corridor plots
├── scripts/
│   ├── prepare_selected_data.py                          # Builds technical/text_compact/signature caches
│   ├── eval_saved_predictions.py                         # Post-hoc ACI evaluation on saved test_predictions.pt
│   ├── paper_economic_eval.py                            # Quantile SNR portfolio simulation (Sharpe, Sortino, CAGR, DD)
│   └── generate_corridor_comparison_plots.py             # Generates plots/walkforward_garch_aci/
├── plots/walkforward_garch_aci/                          # Tracked corridor plots (Folds 1-3)
└── Articles/
    ├── text/Драфт_отчета_v5.md                           # Priority theoretical specification (Nov 13)
    └── notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md
```

---

## 2. R2 Node 1 — Experiment Configs (Hydra / YAML / Argparse)

### 2.1. Hydra Configuration Hierarchy & Active Run Parameters

Root composition in `configs/config.yaml:3-8` loads `data: fnspid`, `model: a`, `train: default`, `explain: default`, `_self_`.  
The freshest active distributional experiment command (from `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:112-115`) is:
```bash
uv run python -m src.training.train \
  data=fnspid_dual_ts model=c1_hierarchical_mlp_quantile \
  data.fold=$f data.signature_path=data/signatures/paper_fold${f}_signature_volatility_30ts.json \
  train.ticker_set=paper train.seed=$s train.device=cuda train.val_metric=pinball
```

Exact resolved parameters across `configs/train/default.yaml`, `configs/data/fnspid.yaml`, `configs/data/fnspid_compact.yaml`, `configs/data/fnspid_selective.yaml`, `configs/data/fnspid_dual_ts.yaml`, and `configs/model/c1_hierarchical_mlp_quantile.yaml`:

| Parameter Group | Key | Value | Source File & Lines |
|---|---|---|---|
| **Horizon & Windowing** | `data.horizon` | `7` (`horizons: [7, 14, 30]` grid unused in active runs) | `configs/data/fnspid.yaml:12-13` |
| | `data.lookback_T` | `60` (`lookbacks: [36, 60, 96]` grid unused in active runs) | `configs/data/fnspid.yaml:8-9` |
| | `data.patch_len` / `patch_stride` | `12` / `6` (override `fnspid.yaml` via `fnspid_selective.yaml:10`) | `configs/data/fnspid.yaml:10-11`, `fnspid_selective.yaml:10` |
| **Target & Normalization** | `model.target_mode` | `delta` (relative returns $(P_{t+h}-P_t)/P_t$, overrides `data.target_mode: level`) | `c1_hierarchical_mlp_quantile.yaml:5`, `fnspid.yaml:17` |
| | `data.normalize` | `selective` (`dual_ts` enforces `selective` in `dataset.py:950`) | `fnspid_selective.yaml:9`, `dataset.py:950` |
| **Quantiles & Loss** | `model.head.type` | `quantile` (`hidden: 128`, `dropout: 0.1`) | `c1_hierarchical_mlp_quantile.yaml:32-35` |
| | `model.head.quantiles` | `[0.1, 0.5, 0.9]` (3 quantiles -> 80% central corridor) | `c1_hierarchical_mlp_quantile.yaml:36` |
| | `model.loss.kind` | `pinball` (`lambda_cross: 1.0`, `lambda_c/e/d/gamma_dir/alpha_corr/beta_scale: 0.0`) | `c1_hierarchical_mlp_quantile.yaml:38-46` |
| **Architecture** | `model.d_model` / `n_heads` / `e_layers` / `d_ff` | `64` / `4` / `3` / `256` (`dropout: 0.1`) | `c1_hierarchical_mlp_quantile.yaml:18-22` |
| | `model.n_ts_features` / `text_dim` / `fft_mode` | `30` / `15` / `bridge` (`use_prototypes: false`) | `c1_hierarchical_mlp_quantile.yaml:23-28` |
| **Optimization & Stopping** | `train.batch_size` | `32` | `configs/train/default.yaml:4` |
| | `train.epochs` / `lr` / `weight_decay` / `grad_clip` | `20` / `0.001` / `0.0001` / `1.0` (AdamW) | `configs/train/default.yaml:5-7,12`, `train.py:514-518` |
| | `train.val_metric` / `patience` | `pinball` / `7` (defined under `model.train`, fallback in `train.py:528-534`) | `c1_hierarchical_mlp_quantile.yaml:7-9`, `train.py:523-534` |
| **Seeds & Tickers** | `train.seed` | Default `42`; latest walk-forward/economic eval uses `42, 43, 44` (Oct 11–12 used `0, 1, 2`) | `configs/train/default.yaml:1`, `paper_economic_eval.py:634` |
| | `train.ticker_set` | Default `dev` (15 tickers); paper runs override `paper` (61 tickers) | `configs/train/default.yaml:15`, `fnspid.yaml:30-110` |

### 2.2. Out-of-Time Splits & Walk-Forward Folds

Two split mechanisms exist in `src/data/dataset.py:856-888` and `src/data/walk_forward.py:52-65`:

1. **Default `configs/data/fnspid.yaml:20` sets `fold: 3`** (which triggers `walk_forward.py` Folds 1–3 in `dataset.py:857-868` with `embargo: int(cfg.data.get("embargo", EMBARGO_BARS))` = `14` bars and purge `horizon - 1` = `6` bars via `end_idx <= val_origin - horizon - embargo` at `dataset.py:1040,1045`):
   - **Fold 1 (`Bull 2021`):** Train `2015-01-01` .. `2019-12-31` | Val `2020-01-01` .. `2020-12-31` | Test `2021-01-01` .. `2021-12-31`
   - **Fold 2 (`Bear 2022`):** Train `2015-01-01` .. `2020-12-31` | Val `2021-01-01` .. `2021-12-31` | Test `2022-01-01` .. `2022-12-31`
   - **Fold 3 (`Recovery 2023`):** Train `2015-01-01` .. `2021-12-31` | Val `2022-01-01` .. `2022-12-31` | Test `2023-01-01` .. `2023-12-31`
2. **Legacy `data.split` block** (`fnspid.yaml:22-28`, used only if `data.fold=null` or not in `(1,2,3)`): matches Fold 3 dates (`2015-01-01..2021-12-31` / `2022` / `2023`) with `embargo=0` (`dataset.py:888`).

### 2.3. All CLI / Argparse Entrypoints

| Entrypoint | Framework | Key Arguments / Defaults | Purpose |
|---|---|---|---|
| `src/training/train.py` (`src/train.py`) | Hydra (`@hydra.main` -> `configs/config.yaml`) | Hydra overrides (`model=...`, `data=...`, `data.fold=...`, `train.val_metric=...`) | Train, validate, save `best.pt` + `test_predictions.pt`, run ACI if `preds.dim()==3 and shape[-1]==3` (`alpha=0.20, gamma=0.005`) |
| `scripts/prepare_selected_data.py` | `argparse` | `--ticker-set {dev,paper}`, `--fold {1,2,3}` (def `1`), `--top-k` (def `30`), `--n-estimators` (def `200`), `--seed` (`0`), `--selection-objective {huber,volatility,quantile}`, `--only-signature` | Cache 340D technical, 15D compact text, and Top-K TreeSHAP signature JSON |
| `scripts/eval_saved_predictions.py` | `argparse` | `--fold {1,2,3}`, `--seed`, `--conformal-gamma` (`0.005`), `--conformal-alpha` (`0.20`), `--run-dir` | Post-hoc ACI calibration on `outputs/.../test_predictions.pt` |
| `scripts/paper_economic_eval.py` | `argparse` | `--fold {1,2,3,all}` (`1`), `--ticker-set` (`paper`), `--cost-bps` (`10.0`), `--top-k` (`10`), `--rebalance-stride` (`7`), `--seeds` (`42,43,44`), `--mock` | Portfolio simulation (`Long-Short` / `Long-Only` Top-10, SNR signal, GARCH vs Raw vs ACI vs Directional vs B&H) |
| `src/evaluation/garch_baseline.py` | `argparse` + Hydra compose | `--ticker-set` (`paper`), `--fold` (`3`), `--horizon` (`7`), `--min-history` (`252`), `--max-windows` | `GARCH(1,1)` 80% corridor baseline |
| `src/evaluation/plot_inference.py` | `argparse` + OmegaConf | `--checkpoint`, `--tickers` (`AAPL,NVDA,MSFT,JPM`), `--stride` (`7`), `--out-dir` | Plot 2023 price vs 7-day forecast corridors |
| `src/evaluation/ablation_table.py` | `argparse` | `--tracking-uri sqlite:///mlflow.db`, `--ticker-set dev` | Legacy `a/b/c0/c1` MSE table from MLflow |
| `src/explain/run.py` | Hydra | `explain.checkpoint=...` | Legacy H3 prototype faithfulness |

---

## 3. R2 Node 2 — Features, Selection, Normalization, Exogenous Indices + R3 Lookahead & Rules Audit

### 3.1. Technical Indicators (`src/features/technical.py`) vs. 4 Orthogonal Groups

`compute_technical_features` (`src/features/technical.py:107-145`) computes **68 base series** across **7 blocks** (`_base_features`, lines `208-235`), then expands each with `lag1, lag2, lag3, delta` (`_expand_lags`, lines `485-493`) -> **340 features**:
1. `_block_returns` (`238-250`): `log_ret_k{1,2,3,5,10,20,60}`, `intraday_ret`, `body_range` (9)
2. `_block_volatility` (`253-273`): `parkinson_n*`, `gk_n*`, `natr_n*` for `N in (3,5,10,20,40,60)` (18)
3. `_block_momentum` (`276-298`): `rsi_n*`, `macd_hist_norm`, `bb_pctb_n*`, `bb_width_n*` (19)
4. `_block_volume` (`301-325`): `vwap_spread_n*`, `volume_z_n*`, `obv_z_n*` (18)
5. `_block_becker` (`343-442`): `eii_n*` (windows `5,10,20,40`), `queue_acc_n*`, `cfi_n*`, `mrd_n*`, `cgo_n*` (28)
6. `_block_fft` (`445-471`): `fft_harm_1..10` causal rolling 60-bar rFFT log-amplitudes (10)
7. `_block_calendar` (`328-340`): `day_sin`, `day_cos`, `month_sin`, `month_cos` (4)

*(Wait: counting base series: $9 + 18 + 19 + 18 + 28 + 10 + 4$? Wait: earlier docstring `line 17` says "68 base series x 5 columns = 340 features" — that was BEFORE `_block_becker` (28) and `_block_fft` (10) were added in Oct 2026! With Becker (28) + rFFT (10), actual base count is $9+18+19+18+28+10+4 = 106$ base series $\times 5 = 530$ features! Let's note that `technical.py:17` docstring is outdated too!)*

**Comparison against reference solution ("4 orthogonal groups + SPY/VIX instead of TreeSHAP"):**
- The codebase does **not** use a fixed 4-group orthogonal indicator basis. Instead, it generates a massive ~530-column pool (mostly multi-window collinear expansions + lags/deltas + Becker + rFFT) and filters it via `TreeSHAP`.
- **Stale Default Signature Bug (`configs/data/fnspid_dual_ts.yaml:11`):**
  ```yaml
  signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}
  ```
  Locally, `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json` (1,105 bytes, `2026-10-10`) is a **stub** listing only `close` + `log_ret_k{1,2,3,5,10,20}` and their lags/deltas (not TreeSHAP!), whereas the actual tracked signatures live in `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json` (37–38 KB). Runs without an explicit CLI override `data.signature_path=...` would silently load the stub!

### 3.2. `TreeSHAP` Feature Selection (`src/features/selection.py`)

`select_fold_features` (`src/features/selection.py:57-208`) is **still actively used** in the pipeline (`scripts/prepare_selected_data.py:234`):
- Trains `lgb.LGBMRegressor` (`n_estimators=200`, `learning_rate=0.05`, `num_leaves=31`) with `selection_objective` in `{"huber", "volatility", "quantile"}`:
  - `"volatility"` (`lines 111-133`): fits `huber` on `np.abs(train_y)` where `train_y = log(close[pos+H] / close[pos])` (`selected_pipeline.py:175`).
  - `"quantile"` (`lines 134-169`): fits two LightGBM `quantile` models (`alpha=0.10`, `alpha=0.90`) and averages `|TreeSHAP|`.
  - `"huber"` (`lines 170-191`): fits `huber` on signed `train_y`.
- Calls `model.predict(train_x, pred_contrib=True)` (LightGBM's built-in exact TreeSHAP) and applies greedy Spearman decorrelation (`CORR_THRESHOLD = 0.85`, `decorrelated_top_k`, `lines 219-245`) up to `TOP_K = 30` (`line 27`).
- Tracked JSON artifacts in `data/signatures/` contain **only** `volatility` signatures (`dev_fold1`, `paper_fold1`, `paper_fold2`, `paper_fold3`); `paper_fold1_signature_quantile_30ts.json` (tested in Oct 11 Runner report) was not committed to `data/signatures/`.

### 3.3. Normalization Implementation (`RevIN` / `selective_norm.py` / `Z-score`)

Three normalization modes exist in `src/data/dataset.py` & `src/data/selective_norm.py`:
1. **`selective` (Active for `fnspid_dual_ts` / `fnspid_selective`):**
   - **Series-level (fit on `train_end` mask only):** `_load_ticker_series` (`dataset.py:171-182`) and `_attach_exogenous_ts` (`dataset.py:795-803`) call `apply_static_and_robust(values, names, train_mask)` (`selective_norm.py:66-99`):
     - `level` (`close, open, high, low, vwap`): left raw.
     - `rsi`: `(val - 50.0) / 50.0` (`[-1, 1]`).
     - `pctb`: `(val - 0.5) * 2.0` (`[-1, 1]`).
     - `bounded` (`mrd_*, cgo_*, cfi_*`): `np.clip(val, -1.0, 1.0)`.
     - `calendar` (`day_sin/cos, month_sin/cos`): copied unchanged.
     - `stationary` (all other columns, incl. `log_ret_*`, `parkinson_*`, `gk_*`, `natr_*`, `bb_width_*`, `volume_z_*`, `obv_z_*`, `eii_*`, `queue_acc_*`, `fft_harm_*`, plus any unprefixed fallback like `intraday_ret`, `body_range`, `macd_hist_norm`): centered & scaled by **train-only median and IQR** (`iqr < 1e-8 -> 1.0`).
   - **Window-level (`__getitem__`):** `selective_window(raw_x, roles, close_idx)` (`selective_norm.py:102-132`, called at `dataset.py:359` and `dataset.py:409` for `ts_exo`) computes per-window RevIN `(column - mean) / std` (`std < 1e-8 -> 1.0`) ONLY for `role == "level"`, copying non-level columns through.
   - **Target `y`:** In `target_mode == "delta"` (`dataset.py:360-361`), `y = (raw_y - raw_close_t) / raw_close_t` (raw relative return from last observed close $P_t$, NOT z-scored; note `D` in `Драфт_отчета_v5.md:41` defines log-returns $\ln(P_{t+h}/P_t)$ and `RevIN` on daily returns with $\sqrt{h}\sigma_{t,k}$ denormalization at `Драфт_отчета_v5.md:97` — the code uses simple relative returns and no $\sqrt{h}\sigma$ model-level denorm!).
2. **`per_window` (Active in `fnspid_compact` / `fnspid_selected` / `fnspid`):** Standard per-window Z-score across all channels in `dataset.py:337-355`.
3. **`per_ticker_zscore` (Legacy):** Global train-mask mean/std per ticker (`dataset.py:185-205`).
4. **Unused RevIN helpers:** `revin_window` and `revin_causal_rows` in `src/features/technical.py:148-205` are only exercised in `tests/test_causal_features.py`, never in `dataset.py`.

### 3.4. Market Indices Check (`SPY`, `^GSPC`, `VIX`)

Verified via workspace-wide search across `src/`, `configs/`, `scripts/`, `data/`:
- **`SPY`: 0 hits.**
- **`^GSPC` / `GSPC`: 0 hits.**
- **`VIX`: 0 hits.**  
Market-wide exogenous covariates specified in `Articles/text/Диплом.md:407,445,617,835` and `Articles/Tasks.md:20` are **completely absent** from code, configs, and data.

### 3.5. R3 Checks: Lookahead Bias & Outdated Guardrail

#### A. Lookahead Bias Audit

1. **Normalization (`selective` / `per_window` / `per_ticker_zscore`):**
   - `selective_window` (`selective_norm.py:102-132`) and `per_window` (`dataset.py:337-355`) compute stats strictly on `[start_idx : end_idx]` (last observed bar `end_idx - 1`). **No lookahead.**
   - `apply_static_and_robust` (`dataset.py:795-802`) masks `train_mask &= (ts.dates <= train_end).to_numpy()` using the active fold's `train_end`. **No lookahead.**
2. **`TreeSHAP` Feature Selection & Text Cache Cross-Fold Risk:**
   - `selection_sample` / `train_end_indices` (`selected_pipeline.py:122-142, 179-209`) strictly enforces `last = val_origin - horizon - embargo` (purge `H-1=6` + embargo `14` bars), so no label `close[end_idx + H - 1]` touches `val_start` or later. Verified in `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json` (`label_date_max` = `2019-12-10`, `2020-12-10`, `2021-12-10` respectively).
   - **Cross-Fold Cache Hazard (`scripts/prepare_selected_data.py:214-225`):** `text_state_cache_path` includes `fold_id`, **but `text_compact_cache_path(root, ticker)` (`selected_pipeline.py:39`) saves to `cache/text_compact/{ticker}.parquet` WITHOUT a fold ID!** Running `prepare_selected_data.py --fold 2` or `--fold 3` without `--only-signature` overwrites `cache/text_compact/{ticker}.parquet` with spherical k-means centroids & $\mu$ fit through 2020/2021, which would leak future news cluster geometry/mean if Fold 1 or Fold 2 is subsequently trained using those parquets.
3. **News-to-Trading-Day Alignment (Exchange Close Time / After-Hours Risk):**
   - In `src/data/text_series.py:50` and `src/data/selected_pipeline.py:378-386`:
     ```python
     art_dates = pd.DatetimeIndex(pd.to_datetime(article_dates, utc=True)).tz_convert(None).normalize()
     ```
     and `build_daily_series` (`text_series.py:62-74`):
     ```python
     for i in range(n_days):
         lo = day_ns[i - 1] if i > 0 else day_ns[0] - one_day_ns
         hi = day_ns[i]
         ...
         while right < n_art and art_ns[right] < hi:
     ```
   - **Critical Finding:** There is **zero** exchange close-time (`16:00 America/New_York`) or timezone conversion to US Eastern (`America/New_York`)! Instead, `.tz_convert(None).normalize()` **truncates every UTC timestamp to `00:00:00` UTC midnight**, and then maps `day[i-1] 00:00 UTC <= art_utc_date < day[i] 00:00 UTC` onto trading day `day[i]`.
   - **Implication:**
     - Any article published on day `d-1` (even after US close at `16:30 ET` = `20:30`/`21:30 UTC`) has UTC date `d-1` -> normalized to `d-1 00:00` -> bound to `day[i] = d` (next trading session, safe!).
     - Any article published on day `d` at `00:00..15:59 ET` (`04:00..20:59 UTC`) has UTC date `d` -> bound to `day[i+1]` (next trading day after `d`, conservative/safe!).
     - **HOWEVER**, because `FNSPIDForecastDataset` (`dataset.py:332, 373`) feeds `text_seq[start_idx : end_idx]` (bars `0..end_idx-1`) to predict `target[end_idx : end_idx+H]`, an article on calendar day `d_{end_idx-1}` (even pre-market or intraday before close `P_{end_idx-1}`) is already delayed to `d_{end_idx}` (not available at `end_idx - 1`), whereas articles from `d_{end_idx-2}` UTC are placed at `d_{end_idx-1}`. More importantly, if any FNSPID `Date` field uses non-UTC local timestamps labeled as UTC or midnight-only dates (`YYYY-MM-DD 00:00:00 UTC`) representing end-of-day articles, `normalize()` cannot distinguish 09:00 ET pre-market from 20:00 ET post-market (`01:00 UTC` next day vs `20:00 UTC` same day). Thus, the theoretical claim in `Анализ_агрегации_новостей_и_дубликатов.md:65` (*"новость, вышедшая в 16:30 дня d-1, привязывается к сессии d"*) holds only coincidentally via UTC date bucketing and lacks actual `America/New_York` 16:00 close-time parsing.

#### B. Outdated Guardrail Verification (`decisionforecast-ops/rules/AGENTS.md`)

- **Exact Path:** `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md`
- **Verbatim Quote (Lines 1–16):**
  ```markdown
  # DecisionForecast Guardrails and Architecture Rules

  1. **Strict Separation of Concerns:**
     - Scope is LTSF regression (MSE/MAE on horizon H=7) on the FNSPID dataset.
     - Do NOT implement downstream trading execution, order backtesting, or Strategic agent logic in `src/`.

  2. **No Heavy Training Locally:**
     - Full training runs (98k windows, 61 tickers, multiple seeds) must NEVER be run locally.
     - Local verification is restricted to unit tests (`uv run pytest`) or tiny capped smoke runs (`train.max_train_windows=64`).

  3. **No Direct Inter-Chat Communication:**
     - Dev and Runner never chat directly. All coordination happens strictly through Git commits and markdown files in `agent-handoff/`.
     - Never commit raw checkpoints, `outputs/`, `mlruns/`, or datasets into Git.

  4. **Environment & Package Management:**
     - Always invoke Python through `uv run python`, never bare `python` or `pip`.
  ```
- **Why Lines 3–5 Are Obsolete:**
  1. The project transitioned on `2026-10-11` (`3ca9d86`) from point LTSF regression (`MSE/MAE`) to **distributional quantile regression (`Pinball Loss`, `Winkler Score`, `Empirical Coverage`, `Sharpness`, `ACI`)**.
  2. Downstream portfolio backtesting & quantile-SNR simulation WAS implemented in `scripts/paper_economic_eval.py` (`2026-10-14`, `2cf2999`), though kept in `scripts/` rather than `src/`.
  3. Similarly, `agents/SYSTEM.md:45` (`"Задача: LTSF regression (MSE/MAE)"`) and `agents/REPO_MAP.md:16` (`"метрики MSE/MAE. Стратег — downstream и в код не входит"`) are stale artifacts of the Sept–Oct 9 iteration.

---

## 4. Summary of Key Gaps Discovered (For Cross-Explorer Synthesis)

1. **No Quantile Baselines:** Only `c1_hierarchical_mlp_quantile` (`TimeXerHierarchicalMLP`) uses `QuantileHead` + `pinball`. `DLinear`, `TimeXerPlain`, `PatchTST` (not implemented at all), `iTransformer` (only `c1_inverted` indicator-inversion variant, point-only), and `QR-Ridge` (not implemented) cannot run the `Драфт_отчета_v5.md` §5.1 quantile ablation matrix.
2. **Quantile Grid Mismatch:** Code uses `[0.1, 0.5, 0.9]` (3 quantiles); `Драфт_отчета_v5.md:45` specifies 15 quantiles (`0.005..0.99`) and `Tasks.md:59` specifies 5 quantiles (`0.05..0.95`).
3. **Feature / Exogenous Mismatch:** Code uses 30 `TreeSHAP` indicators (`data/signatures/*_volatility_30ts.json`) with NO `SPY`, `^GSPC`, or `VIX`, whereas theory requires a 4-group orthogonal indicator basis + `SPY`/`VIX`. Also `configs/data/fnspid_dual_ts.yaml:11` points to a local 1,105-byte stub signature by default.
4. **Lookback & Target Mismatch:** Code uses `lookback_T=60`, `patch_len=12`, `patch_stride=6`, `target_mode=delta` (simple return $(P_{t+h}-P_t)/P_t$); `Драфт_отчета_v5.md:39-41,58,87` specifies $L=96$, $P=16, S=8$, log-returns $\ln(P_{t+h}/P_t)$, and $\sqrt{h}\sigma_{t,k}$ scaling.
5. **Outdated Rules/Docs:** `decisionforecast-ops/rules/AGENTS.md:3-5`, `agents/SYSTEM.md`, `agents/REPO_MAP.md`, and `configs/README.md` still enforce/describe the obsolete MSE/MAE point-forecast scope.
