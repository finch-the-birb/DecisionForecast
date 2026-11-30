# Handoff Report — Explorer 2 (Static Code Audit of `src/`, `scripts/`, `tests/`)

## 1. Observation

All files under `src/`, `scripts/`, and `tests/` were enumerated and inspected statically (no training, no pipeline execution, no file modifications).

1. **FinBERT & Text Extraction:**
   - `src/data/embeddings.py:53-153` (`TextEmbeddingCache`) loads `sentence_transformers.SentenceTransformer` configured in `configs/data/fnspid.yaml:116-118` to `FinLang/finance-embeddings-investopedia` (`dim: 768`), returning `model.encode(..., normalize_embeddings=True)`.
   - `src/data/text_compact.py:236-281` (`finbert_probabilities`) loads `ProsusAI/finbert` via `AutoModelForSequenceClassification` and extracts 3-class `.logits` (`line 279`), converted via `sentiment_features` (`lines 75-98`) into 5D `[sent_pos, sent_neg, sent_neu, sent_polarity, sent_entropy]`, stacked with 10D cosine similarities (`event_prototype_features`, `lines 144-154`) to spherical k-means centroids (`fit_spherical_kmeans`, `lines 101-141`) over the 768D `SentenceTransformer` embeddings.
   - Regex search across `src/`, `scripts/`, `tests/` confirmed zero occurrences of `hidden_states`, `ScalarMix`, `Gated`, `MIL`, `bottleneck`, `TimeMMD`.
2. **Daily News Aggregation & Alignment:**
   - `src/data/text_series.py:38, 50, 70-82` (`build_daily_series`): normalizes `article_dates` to UTC midnight (`pd.to_datetime(article_dates, utc=True).tz_convert(None).normalize()`), assigns `[day_ns[i-1], day_ns[i])` to trading day `i`, aggregates via `vecs[left:right].mean(axis=0) - mu`, and decays missing days by `exp(-lam)`.
   - `src/data/dataset.py:630-632`: raises `ValueError` if `daily_agg != "mean"`.
   - `src/data/selected_pipeline.py:378-386` (`_naive_days`): likewise uses `utc=True` + `.tz_convert(None).normalize()`. Zero references to `16:00` or `America/New_York`.
3. **Text Projection & Fusion:**
   - `src/models/timexer_hierarchical.py:246` (`TimeXerHierarchical` / `TimeXerHierarchicalMLP`): `self.text_proj = nn.Linear(self.text_dim, d_model)` (15 -> `d_model`), no `LayerNorm`, no `Dropout`.
   - `src/models/timexer_dual.py:321` (`TimeXerDual`), `src/models/timexer_c1_compact.py:79`, `src/models/timexer_selected.py:82`, `src/models/timexer_late_fusion.py:96`, `src/models/timexer_inverted.py:125`: single `nn.Linear(15, d_model)`.
4. **Model Architectures & Quantile Support:**
   - `src/models/timexer_hierarchical_mlp.py:18-86` (`TimeXerHierarchicalMLP`) is the ONLY model using `build_head` (`src/models/heads.py:108-143`) -> `QuantileHead` (`src/models/heads.py:46-84`) outputting `[B, horizon, K]` with `torch.sort(out, dim=-1)` (`line 83`).
   - `src/models/dlinear.py:48-67` (`DLinear`): point-only `[B, H]`, explicitly discards text (`del text, text_seq, _kwargs`, `line 56`).
   - `src/models/timexer_plain.py:54-65`, `timexer_inverted.py:134`, `timexer_dual.py:342`, `timexer_hierarchical.py:267`, `timexer_factored.py:117`, `timexer_late_fusion.py:114`, `timexer_c1_compact.py:88`, `timexer_selected.py:87`, `timexer_b.py:70`, `timexer_c0.py:79`, `timexer_c1.py:67`, `timexl_a.py:106`: ALL use `ForecastHead` or `FlattenHead` outputting point `[B, H]`. `PatchTST` and `QR-Ridge` do not exist.
5. **Losses & Training Wiring:**
   - `src/models/losses.py:51-80, 94-106`: implements unweighted `pinball_loss` and 3-quantile `non_crossing_penalty`. Zero `WQL` or `Patton` loss.
   - `src/training/train.py:682-694`: calls `model.compute_loss(...)` without forwarding `quantiles=head_quantiles`.
   - `src/training/train.py:611`: references undefined `model_variant`.
6. **Calibration, Metrics & Backtesting:**
   - `src/evaluation/conformal.py:22-127` (`apply_adaptive_conformal_inference`): online ACI loop over `test_preds` `[N, H, 3]` scaling interval widths via `norm.ppf(1.0 - alpha_t / 2.0) / z_nom` around `q_med_base`. No `CQR` (`val` calibration window / signed nonconformity quantile).
   - `src/evaluation/metrics.py:101-176`: implements `empirical_coverage`, `tunnel_sharpness`, `winkler_score`, `compute_quantile_metrics` (`pinball`), `compute_naive_historical_corridor_metrics`. Regex search confirmed zero occurrences of `Kupiec`, `Christoffersen`, `Diebold`, `MCS`, `CRPS`, `WQL`, `Patton`.
   - `scripts/paper_economic_eval.py:121-263`: heuristic ETO top-K equal-weight simulation driven by `compute_quantile_snr_signal` (`q50 / (q90 - q10 + eps)`) and `cost_bps * 1e-4 * turnover`. No convex/differentiable portfolio optimization or `LoRA`.
   - `tests/`: `test_all_4_architectures.py:157-166`, `test_capacity_budgets.py:116-119`, `test_model_tokens.py:52-53, 87-144` assert outdated attributes/layer-counts incompatible with current `TimeXerDual`/`TimeXerHierarchical`.

## 2. Logic Chain

1. From Observations 1–3, the codebase never implemented FinBERT hidden-layer extraction (Layer 11 / Scalar Mix 9–12), `768→16` regularized bottleneck, `T2` Gated Attention MIL, `Time-MMD Late Fusion`, or `16:00 ET` market-close alignment; instead it relies on frozen 15D compact features (`ProsusAI/finbert` 3 logits -> 5D + 10D `SentenceTransformer` k-means cosines), `T1` daily mean pooling centered on UTC-normalized days, and unregularized `nn.Linear(15, d_model)` injection.
2. From Observations 4–5, the transition from point forecasting to quantile forecasting is incomplete: only `TimeXerHierarchicalMLP` (`head.type="quantile"`) outputs quantile corridors with `pinball_loss`, while all baselines (`DLinear`, `TimeXerPlain`, `TimeXerInverted`, etc.) remain `[B, H]` point models, `PatchTST`/`QR-Ridge`/`WQL`/`Patton` are absent, and `train.py` has wiring bugs (`quantiles` not passed to `compute_loss`; undefined `model_variant`).
3. From Observation 6, uncertainty evaluation lacks `CQR` and all statistical coverage/comparison tests (Kupiec, Christoffersen, DM, MCS, CRPS), `conformal.py` uses Gaussian-Z rescaling with multi-ticker state bleed and 1-step vs `H=7` feedback lag, and portfolio simulation (`scripts/paper_economic_eval.py`) is an offline ETO heuristic with a calendar-indexing bug (`step_days` on union dates), not ready for end-to-end differentiable portfolio optimization without replacing ACI and adding panel batching.

## 3. Caveats

- Static audit only; `uv run pytest` was not executed to preserve strictly static constraints, so runtime failures of stale tests (`test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py`) are inferred from source inspection.
- Diagram generation scripts (`scripts/generate_*diagram*.py`, `scripts/generate_corridor_comparison_plots.py`) and purge scripts (`scripts/purge_agent_handoff_history.*`) were excluded from deep reading as non-modeling utilities.

## 4. Conclusion

The actual active codebase comprises `TimeXerHierarchicalMLP` (with `QuantileHead` + `pinball_loss`), `dual_ts` / `selected_40d` data pipelines (with TreeSHAP selection still active in `src/features/selection.py` and `scripts/prepare_selected_data.py`), `conformal.py` (Gaussian-Z ACI), `garch_baseline.py`, and `scripts/paper_economic_eval.py` (ETO top-K heuristic). All other `TimeXer*` / `TimeXLModelA` / `explain` / `ablation` modules are legacy point-forecast artifacts. Major gaps exist against all three theoretical reference solutions (R3.2, R3.3, R3.4) and against statistical validation requirements (R2.5). Full evidence and file-by-file classification are saved in `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_2\analysis.md`.

## 5. Verification Method

- Inspect `analysis.md` at `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_2\analysis.md`.
- Independently verify symbol absences via:
  `Select-String -Path (Get-ChildItem -Recurse -Include *.py -Path src, tests) -Pattern "\b(PatchTST|iTransformer|QR_Ridge|Kupiec|Christoffersen|Diebold|MCS|CRPS|WQL|Patton|CQR|ScalarMix|Gated|MIL|LoRA|16:00|New_York|bottleneck|hidden_states|TimeXerQR|TimeMMD)\b" -CaseSensitive:$false`
- Verify stale test assertions and `src/training/train.py:611,682-694` by reading the cited line ranges directly, or (outside static audit) running `uv run pytest tests/test_all_4_architectures.py tests/test_capacity_budgets.py tests/test_model_tokens.py`.
