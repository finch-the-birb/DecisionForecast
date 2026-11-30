# BRIEFING — 2026-11-21T18:06:00Z

## Mission
Static deep-code audit of `src/`, `scripts/`, and `tests/` for Text/FinBERT + Fusion (R2 Node 3, R3.3), Model Architectures & Losses (R2 Node 4, R3.2), Uncertainty Calibration / Metrics / Portfolio Backtest (R2 Node 5, R3.4), and Legacy vs Actual classification.

## 🔒 My Identity
- Archetype: Teamwork Explorer
- Roles: Investigation, Synthesis
- Working directory: `c:\Users\finch\dev\DecisionForecast`
- State folder: `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_2`
- Original parent: `b5dd7985-b580-4a49-b905-fa365eaa146a`
- Milestone: Static Repository Audit (Survey 2)

## 🔒 Key Constraints
- STRICTLY STATIC AUDIT: Do NOT run model training, full data pipelines, or modify/delete any repo files.
- Write `BRIEFING.md`, `progress.md`, `analysis.md`, `handoff.md` ONLY inside state folder.
- Every finding MUST cite exact relative file paths, line numbers, class/function names, and verified code snippets.
- Do NOT rely on file/folder names or docs without reading actual source code.

## Current Parent
- Conversation ID: `b5dd7985-b580-4a49-b905-fa365eaa146a`
- Updated: 2026-11-21T18:06:00Z

## Investigation State
- **Explored paths**:
  - `ORIGINAL_REQUEST.md`
  - `src/data/*` (`embeddings.py`, `text_compact.py`, `text_series.py`, `dataset.py`, `collate.py`, `selected_pipeline.py`, `selective_norm.py`, `walk_forward.py`, `paths.py`)
  - `src/features/*` (`technical.py`, `selection.py`)
  - `src/models/*` (all 19 `.py` files)
  - `src/evaluation/*` (all 7 `.py` files)
  - `src/explain/*` (all 6 `.py` files)
  - `src/training/train.py`, `src/train.py`, `src/utils/*`
  - `scripts/*` (`download_fnspid.py`, `load_fnspid.py`, `precache_fnspid_news.py`, `precache_text_embeddings.py`, `prepare_selected_data.py`, `eval_saved_predictions.py`, `paper_economic_eval.py`)
  - `tests/*` (inspected key suites + enumerated all test functions)
  - `configs/data/fnspid.yaml`, `configs/data/fnspid_dual_ts.yaml`, `configs/model/c1_hierarchical_mlp_quantile.yaml`
- **Key findings**:
  - **R2.3 / R3.3 (Text/FinBERT + Fusion)**: No FinBERT Layer 11 or Scalar Mix (layers 9–12), no `768->16` bottleneck with `LayerNorm+Dropout(0.3-0.5)`, and no `Gated Attention MIL`. Active pipeline uses `SentenceTransformer("FinLang/finance-embeddings-investopedia")` (768D) -> spherical k-means (K=10) + `ProsusAI/finbert` 3 classification logits -> 5D sentiment = 15D frozen vector, aggregated daily via `T1` unweighted mean (`daily_agg == "mean"`), normalized to UTC midnight `.normalize()` (no `16:00 ET` market-close cutoff), projected via a single `nn.Linear(15, d_model)` without bottleneck regularization.
  - **R2.4 / R3.2 (Models & Losses)**: Only `TimeXerHierarchicalMLP` (`head.type="quantile"`) outputs quantiles `[B, H, 3]` with `torch.sort` in `QuantileHead`. No `TimeXerQR`, `PatchTST`, `QR-Ridge`, or `iTransformer` (only `TimeXerInverted` hybrid). All baselines (`DLinear`, `TimeXerPlain`, `TimeXerDual`, `TimeXerHierarchical`, `TimeXerInverted`, `TimeXerLateFusion`, etc.) remain point-forecast (`[B, H]`); `DLinear` ignores text. No `Time-MMD Late Fusion` wrapper. Only `pinball_loss` + `non_crossing_penalty` exist; no `WQL` or `Patton` loss. Latent `NameError` in `src/training/train.py:611` (`model_variant` undefined).
  - **R2.5 / R3.4 (Calibration, Metrics, Backtest)**: No `CQR` (no held-out calibration window/scores); `conformal.py` implements online ACI using Normal `norm.ppf(1 - alpha_t/2) / z_nom` multiplicative scaling around median (with multi-ticker state bleed and 1-step vs H=7 delay mismatch). Zero statistical tests (no Kupiec, Christoffersen, DM, MCS) and no CRPS/WQL. `scripts/paper_economic_eval.py` is pure heuristic ETO (`SNR = q50 / (q90 - q10)` top-K equal-weight), not convex/differentiable portfolio optimization.
  - **Tests**: Stale/broken tests exist (`test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`) targeting pre-refactor `TimeXerDual`/`TimeXerHierarchical`.
- **Unexplored areas**: Diagram generator scripts (`scripts/generate_*_diagram*.py`, `generate_corridor_comparison_plots.py`) and purge scripts (`scripts/purge_agent_handoff_history.*`) excluded from deep reading as non-modeling utilities.

## Key Decisions Made
- Verified every negative claim (absence of CQR, Kupiec, Christoffersen, DM, MCS, CRPS, WQL, Patton, PatchTST, QR-Ridge, Gated Attention MIL, Scalar Mix, Time-MMD, 16:00 ET cutoff) via full-tree regex search + direct file reads.

## Artifact Index
- `.agents/teamwork/teamwork_explorer_survey_2/DISPATCH.md` — Dispatch log
- `.agents/teamwork/teamwork_explorer_survey_2/BRIEFING.md` — Persistent working memory
- `.agents/teamwork/teamwork_explorer_survey_2/progress.md` — Heartbeat & step tracking
- `.agents/teamwork/teamwork_explorer_survey_2/analysis.md` — Comprehensive audit report
- `.agents/teamwork/teamwork_explorer_survey_2/handoff.md` — 5-component handoff report
