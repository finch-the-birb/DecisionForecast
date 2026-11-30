# Deep Static Code Audit: `src/`, `scripts/`, and `tests/` (Survey 2)

**Executive Summary:** Across `src/`, `scripts/`, and `tests/`, the repository implements a single distributional quantile model (`TimeXerHierarchicalMLP` with `QuantileHead` and unweighted `pinball_loss`), an online Gaussian-rescaled ACI loop (`src/evaluation/conformal.py`), a 15D frozen text branch combining `ProsusAI/finbert` 3-class probabilities with spherical k-means over 768D `FinLang/finance-embeddings-investopedia` embeddings, and an ETO top-K heuristic backtester (`scripts/paper_economic_eval.py`). Critically, **none** of the advanced theoretical targets—FinBERT Layer 11 / Scalar Mix 9–12, `768→16` regularized bottleneck, Gated Attention MIL (`T2`), two-level `Time-MMD Late Fusion`, `16:00 ET` after-hours cutoff, quantile-converted baselines (`PatchTST`, `DLinear`, `iTransformer`, `QR-Ridge`), `WQL`/`Patton` losses, `CQR`, statistical tests (Kupiec, Christoffersen, DM, MCS, CRPS), or differentiable portfolio layers—exist in the codebase.

---

## 1. R2 Node 3 — Text Branch (FinBERT + Fusion) & R3.3 Check

### 1.1 FinBERT & Sentence Embedding Extraction (No Layer 11 / No Scalar Mix 9–12)

Two separate text extraction paths exist, both operating offline into disk caches:

1. **768D Frozen Sentence Embeddings (`src/data/embeddings.py`):**
   - `TextEmbeddingCache` (`src/data/embeddings.py:53-192`) wraps `sentence_transformers.SentenceTransformer` (`src/data/embeddings.py:116-140`):
     ```python
     # src/data/embeddings.py:116-120, 146-153
     from sentence_transformers import SentenceTransformer
     self._model = SentenceTransformer(self.model_name, device=self.device_str)
     self._model.max_seq_length = self.max_seq_tokens
     ...
     vecs = self.model.encode(
         payloads,
         batch_size=self.encode_batch_size,
         normalize_embeddings=True,
         show_progress_bar=False,
         device=self.device_str,
     )
     ```
   - Configured in `configs/data/fnspid.yaml:116-118` as `encoder: FinLang/finance-embeddings-investopedia` (`dim: 768`), explicitly noted as *"Frozen finance embedding model (not FinBERT)"*.
   - **No hidden-state layer indexing** (`output_hidden_states=True`, Layer 11, or Scalar Mix over layers 9–12) exists anywhere.

2. **15D Compact Text with FinBERT Logits (`src/data/text_compact.py` + `scripts/prepare_selected_data.py`):**
   - `finbert_probabilities` (`src/data/text_compact.py:236-281`) loads `ProsusAI/finbert` via `AutoModelForSequenceClassification` and extracts **only the 3 classification logits** (`positive`, `negative`, `neutral`):
     ```python
     # src/data/text_compact.py:259-281
     tokenizer = AutoTokenizer.from_pretrained(model_name)
     model = AutoModelForSequenceClassification.from_pretrained(model_name)
     ...
     logits = model(**encoded).logits.detach().cpu().numpy()
     chunks.append(probabilities_from_logits(logits))
     ```
   - `sentiment_features` (`src/data/text_compact.py:75-98`) maps `[N, 3]` softmax probabilities to 5D: `sent_pos`, `sent_neg`, `sent_neu`, `sent_polarity` (`P_pos - P_neg`), and `sent_entropy` (`-sum(p log p)`).
   - `fit_compact_state` (`src/data/text_compact.py:170-202`) fits `K=10` spherical k-means centroids (`fit_spherical_kmeans`, `lines 101-141`) on the **768D `SentenceTransformer` embeddings** (from `TextEmbeddingCache`, invoked in `scripts/prepare_selected_data.py:172-213`), restricted to train articles (`train_article_mask`).
   - `article_compact_features` (`src/data/text_compact.py:157-167`) concatenates 5D FinBERT sentiment + 10D cosine similarities (`event_prototype_features`, `lines 144-154`) into `[N, 15]` (`COMPACT_DIM = 15`).

### 1.2 Intra-Day Aggregation (`T1` Mean Pooling Only; Zero `T2` Gated Attention MIL)

- `build_daily_series` (`src/data/text_series.py:23-84`) aggregates all articles falling in `[day_ns[i-1], day_ns[i])` using **unweighted arithmetic mean** (`T1`), centered by train-split article mean `mu`, with exponential decay `exp(-lam)` (`DECAY_LAMBDA = 0.03`) on missing days:
  ```python
  # src/data/text_series.py:70-82
  if right > left:
      raw_mean = vecs[left:right].mean(axis=0)
      e[i] = raw_mean - mu
      has_news[i] = True
      seen_news = True
  elif not seen_news:
      e[i] = 0.0
  elif missing_policy == "zero":
      e[i] = 0.0
  elif missing_policy == "carry":
      e[i] = e[i - 1]
  else:
      e[i] = e[i - 1] * np.float32(np.exp(-float(lam)))
  ```
- `build_compact_daily_series` (`src/data/text_compact.py:205-233`) delegates directly to `build_daily_series`.
- `_attach_text_series` (`src/data/dataset.py:630-632`) enforces:
  ```python
  if daily_agg != "mean":
      raise ValueError(f"daily_agg={daily_agg!r}; only mean is implemented")
  ```
- Window-level pooling `pool_window` (`src/data/text_series.py:87-114`) supports `"last"`, `"mean"`, `"recency_weighted"` for the `[B, D]` pooled vector (`batch["text"]`), while `batch["text_seq"]` is `[B, T, D]`.
- **Gated Attention MIL (`T2`)** does **not** exist anywhere in `src/`, `scripts/`, or `tests/`.

### 1.3 Projection / Bottleneck (`768→16` with `LayerNorm` + `Dropout 0.3–0.5` Absent)

- All active 15D models project `text_dim=15` directly to `d_model` via a **single linear layer** with no `LayerNorm` and no `Dropout`:
  - `TimeXerHierarchical` / `TimeXerHierarchicalMLP`: `self.text_proj = nn.Linear(self.text_dim, d_model)` (`src/models/timexer_hierarchical.py:246`).
  - `TimeXerDual`: `self.text_proj = nn.Linear(self.text_dim, d_model)` (`src/models/timexer_dual.py:321`).
  - `TimeXerC1Compact` (`src/models/timexer_c1_compact.py:79`), `TimeXerSelected` (`src/models/timexer_selected.py:82`), `TimeXerLateFusion` (`src/models/timexer_late_fusion.py:96`): `self.exo_embed = nn.Linear(self.text_dim, d_model)`.
  - `TimeXerInverted` (`src/models/timexer_inverted.py:125`): `self.g_text = nn.Linear(self.text_dim, d_model)`.
- Legacy 768D models:
  - `TimeXerB` (`src/models/timexer_b.py:64-68`) and `TimeXLModelA` (`src/models/timexl_a.py:100-104`): `nn.Linear(text_dim, text_hidden) -> nn.ReLU() -> nn.Linear(text_hidden, d_model)` (no `LayerNorm`, no `Dropout`).
  - `TimeXerC0` (`src/models/timexer_c0.py:74`) and `TimeXerC1` (`src/models/timexer_c1.py:65`): single `nn.Linear(text_dim, d_model)`.

### 1.4 Fusion in `TimeXer` & Baselines (No `Time-MMD Late Fusion` Wrapper)

- **No two-level `Time-MMD Late Fusion` (`Unimodal -> Multimodal Wrapper`)** exists in `src/`.
- `TimeXerHierarchical` (`src/models/timexer_hierarchical.py:33-155, 326-330`) uses a 3-layer sequential cross-attention hierarchy on endogenous patches + two learnable global tokens `[P; G_ts; G_text]`:
  - Layer 1 (`_HierarchicalLayer1`): self-attn over `[P; G_ts; G_text]`, then `G_ts` cross-attends to `cross_ts` (`[B, n_ts_features (+6 if bridge), d_model]`).
  - Layer 2 (`_HierarchicalLayer2`): self-attn, then `G_text` cross-attends to `cross_text` (`[B, L_text, d_model]`).
  - Layer 3 (`_HierarchicalLayer3`): consolidation self-attn + Conv1d FFN.
- **Baselines fusion support:**
  - `DLinear` (`src/models/dlinear.py:48-67`): **Ignores text entirely** (`del text, text_seq, _kwargs` at line 56); appends `ts` via naive channel concatenation only when `x.size(-1) + ts.size(-1) == self.n_features` (lines 57-58).
  - `TimeXerPlain` (`src/models/timexer_plain.py:54-65`): **Ignores text and exogenous ts** (`del text, text_seq, _kwargs` at line 61).
  - `TimeXerInverted` (`src/models/timexer_inverted.py:65-184`): Internal layer cross-attention (`_InvertedLayer`: `G_text <- text_exo`, self-attn, `patches <- variates`), NOT `Time-MMD Late Fusion`.
  - `TimeXerLateFusion` (`src/models/timexer_late_fusion.py:34-173`): Fuses `z_tech = tech_mlp(indicators[:, -1, :])` via `LayerNorm(z_patch + z_tech)`, while text still enters inside encoder cross-attention.
  - `PatchTST` and `QR-Ridge`: **Not implemented anywhere in `src/` or `scripts/`.**

### 1.5 News-to-Trading-Day Alignment (No `16:00 ET` Cutoff; UTC Midnight Truncation)

- Both `build_daily_series` (`src/data/text_series.py:38, 50`) and `article_bound_index` / `_naive_days` (`src/data/selected_pipeline.py:72-101, 378-386`) convert timestamps to **UTC** and truncate to `00:00:00` via `.normalize()`:
  ```python
  # src/data/text_series.py:50, 62-70
  art_dates = pd.DatetimeIndex(pd.to_datetime(article_dates, utc=True)).tz_convert(None).normalize()
  ...
  for i in range(n_days):
      lo = day_ns[i - 1] if i > 0 else day_ns[0] - one_day_ns
      hi = day_ns[i]
      # articles in [lo, hi) bind to trading day i
  ```
- **Consequence:**
  1. There is **no** `America/New_York` conversion and **no** `16:00 ET` market-close cutoff.
  2. For date-only timestamps (`00:00:00 UTC`), `[day[i-1], day[i])` binds day `i-1`'s news to trading day `i` (next-session binding), and `FNSPIDForecastDataset.__getitem__` (`src/data/dataset.py:373`) slices `ts.text_seq[start_idx : end_idx]` (exclusive of `end_idx`), preventing direct same-day lookahead for date-only records.
  3. However, intraday timestamps after `19:00 EST` (`00:00 UTC` next day in winter) or `20:00 EDT` (`00:00 UTC` next day in summer) shift UTC calendar day by +1 (introducing up to 1 extra trading day lag), while `compute_train_mu` (`src/data/text_series.py:169-174`) filters by `(dates <= train_end)` on UTC-normalized article dates rather than bound trading session dates (unlike `train_article_mask` in `src/data/selected_pipeline.py:103-119`, which checks bound trading session dates).
  4. Also note a normalization nuance in `src/data/dataset.py:409`: in `dual_ts` mode, `selective_window(raw_exo, self.ts_roles, 0)` passes `close_idx=0` for exogenous indicators after `apply_static_and_robust` (`line 802`), which works as long as exogenous indicators contain no `"level"` columns (`selective_norm.py:15, 118-126`).

---

## 2. R2 Node 4 — Model Architectures & Loss Functions & R3.2 Check

### 2.1 `TimeXerHierarchicalMLP` (`TimeXerQR`) & Quantile Head

- **No class named `TimeXerQR` exists.** Quantile forecasting is implemented via `TimeXerHierarchicalMLP` (`src/models/timexer_hierarchical_mlp.py:18-86`) with `head_type="quantile"` (configured in `configs/model/c1_hierarchical_mlp_quantile.yaml:3-46`).
- `TimeXerHierarchicalMLP` subclasses `TimeXerHierarchical` (`src/models/timexer_hierarchical.py:157-413`) and replaces `self.head` with `build_head` (`src/models/heads.py:108-143`):
  ```python
  # src/models/heads.py:46-84
  class QuantileHead(nn.Module):
      ...
      self.net = nn.Sequential(
          nn.Flatten(start_dim=-2),
          nn.Linear(self.head_nf, self.hidden),
          nn.GELU(),
          nn.Dropout(dropout),
          nn.Linear(self.hidden, self.horizon * self.n_quantiles),
      )

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          out = self.net(x).view(x.size(0), self.horizon, self.n_quantiles)
          # Гарантия монотонности q_0.10 <= q_0.50 <= q_0.90 вдоль последнего измерения
          out, _ = torch.sort(out, dim=-1)
          return out
  ```
- **Monotonic non-crossing:** Guaranteed structurally by `torch.sort(out, dim=-1)` (`heads.py:83`), producing `[B, H, K]`.

### 2.2 Baseline & Sibling Model Quantile Conversion Status

Every other neural model in `src/models/` remains **point-forecast only (`[B, H]`)**:

| Model Class | File & Line | Head Used | Output Shape | Supports Quantile `tau`? | Supports Text? |
|---|---|---|---|---|---|
| `TimeXerHierarchicalMLP` | `src/models/timexer_hierarchical_mlp.py:18-86` | `build_head` (`QuantileHead`/`RegressionHead`/`LinearHead`) | `[B, H, K]` or `[B, H]` | **Yes** (only one) | Yes (15D) |
| `TimeXerHierarchical` | `src/models/timexer_hierarchical.py:157-413` | `FlattenHead` (`linear`/`mlp`) | `[B, H]` | **No** | Yes (15D) |
| `TimeXerDual` | `src/models/timexer_dual.py:236-485` | `FlattenHead` (`linear`/`mlp`) | `[B, H]` | **No** | Yes (15D) |
| `TimeXerInverted` | `src/models/timexer_inverted.py:65-224` | `ForecastHead` (`linear`/`mlp`) | `[B, H]` | **No** | Yes (15D) |
| `TimeXerFactored` | `src/models/timexer_factored.py:31-218` | `ForecastHead` | `[B, H]` | **No** | Yes (15D) |
| `TimeXerLateFusion` | `src/models/timexer_late_fusion.py:34-224` | `ForecastHead` | `[B, H]` | **No** | Yes (15D) |
| `TimeXerC1Compact` | `src/models/timexer_c1_compact.py:28-156` | `ForecastHead` | `[B, H]` | **No** | Yes (15D) |
| `TimeXerSelected` | `src/models/timexer_selected.py:39-145` | `ForecastHead` | `[B, H]` | **No** | Yes (15D) |
| `TimeXerPlain` | `src/models/timexer_plain.py:13-76` | `ForecastHead` | `[B, H]` | **No** | **No** (`del text, text_seq`) |
| `DLinear` | `src/models/dlinear.py:30-78` | `nn.Linear(seq_len, horizon)` | `[B, H]` | **No** | **No** (`del text, text_seq`) |
| `TimeXerB` / `C0` / `C1` / `TimeXLModelA` | `timexer_b.py`, `timexer_c0.py`, `timexer_c1.py`, `timexl_a.py` | `ForecastHead` | `[B, H]` | **No** | Yes (768D) |
| `PatchTST` / `QR-Ridge` | — | — | — | **Not in repo** | — |

### 2.3 Loss Functions (`src/models/losses.py`, `src/models/outputs.py`)

- `pinball_loss` (`src/models/losses.py:51-71`):
  ```python
  for i, tau in enumerate(quantiles):
      err = target - pred[..., i]
      losses.append(torch.max(tau * err, (tau - 1.0) * err))
  return torch.stack(losses, dim=-1).mean()
  ```
- `non_crossing_penalty` (`src/models/losses.py:74-80`):
  ```python
  diff1 = F.relu(pred[..., 0] - pred[..., 1])
  diff2 = F.relu(pred[..., 1] - pred[..., 2])
  return (diff1 + diff2).mean()
  ```
  - Hardcoded to 3 quantiles (`0, 1, 2`). Because `QuantileHead.forward` already applies `torch.sort(out, dim=-1)`, `l_cross` is always `0.0` during training with `QuantileHead`.
- **Training bug in `src/training/train.py`:**
  1. Line `682-694`: `model.compute_loss(...)` is called **without** passing `quantiles=head_quantiles`, so `compute_pred_loss` / `compute_task_loss` always uses the default `(0.1, 0.5, 0.9)` regardless of `cfg.model.head.quantiles`!
  2. Line `611`: `or model_variant in {"timexer_dual", "timexer_hierarchical", "timexer_hierarchical_mlp"}` references an **undefined local variable `model_variant`** (defined only in `build_model` as `variant` at line 189, not in `run_training`), which will raise `NameError` for any model name not matched by lines 608-610.
- **Missing losses:** **No `WQL` (Weighted Quantile Loss)** and **no `Patton` loss** exist anywhere in `src/`. Legacy point losses (`mse`, `huber`, `directional`, `correlation`, `huber_directional`, `scale_penalty`) remain in `src/models/losses.py:8-48, 108-132`.

---

## 3. R2 Node 5 — Uncertainty Calibration, Metrics & Portfolio Backtest & R3.4 Check

### 3.1 `ACI` Implementation & Absence of `CQR` (`src/evaluation/conformal.py`)

- **No `CQR` (Conformalized Quantile Regression)** implementation exists (`val` calibration split is never used to compute nonconformity scores `max(q_low - y, y - q_high)`).
- `apply_adaptive_conformal_inference` (`src/evaluation/conformal.py:22-127`) implements online ACI over `[N, H, 3]` test predictions:
  ```python
  # src/evaluation/conformal.py:74-105
  z_nom = float(norm.ppf(1.0 - alpha / 2.0))
  ...
  for t in range(N):
      alphas_history.append(alpha_t.copy())
      z_t = norm.ppf(1.0 - alpha_t / 2.0)
      scale_t = torch.from_numpy(z_t / z_nom).float().to(device)  # [H]
      ...
      q_low_cal = q_med_base - scale_t * (q_med_base - q_low_base)
      q_high_cal = q_med_base + scale_t * (q_high_base - q_med_base)
      ...
      err_t = ((y_t < q_low_cal) | (y_t > q_high_cal)).float().cpu().numpy()
      alpha_t = np.clip(alpha_t + gamma * (alpha - err_t), min_alpha, max_alpha)
  ```
- **Methodological defects in `conformal.py`:**
  1. Uses **Gaussian `norm.ppf` multiplicative scaling** rather than empirical conformal quantile calibration (`CQR`).
  2. **Multi-ticker concatenation bleed:** `FNSPIDForecastDataset` builds `test_idx` ticker-by-ticker (`src/data/dataset.py:1024-1062`), and `train.py:838-840` passes the concatenated `test_preds` `[N, H, 3]` directly into `apply_adaptive_conformal_inference`, so `alpha_t` leaks across tickers and resets only by drifting.
  3. **Horizon-7 feedback delay mismatch:** `alpha_t` is updated immediately at step `t` using `y_t` before step `t+1`, ignoring that `H=7` returns are not realized for `7` trading bars on daily overlapping windows.

### 3.2 Evaluation Metrics & Statistical Tests (`src/evaluation/metrics.py`, `garch_baseline.py`)

- **Implemented in `src/evaluation/metrics.py`:**
  - Point/return metrics: `mse` (`line 9`), `mae` (`line 13`), `directional_accuracy` (`line 23`), `compute_delta_metrics` (`line 44`).
  - Quantile/interval metrics: `empirical_coverage` (`line 101`), `tunnel_sharpness` (`line 119`), `winkler_score` (`line 132`), `compute_quantile_metrics` (`line 155`, which also logs `pinball`), `compute_naive_historical_corridor_metrics` (`line 179`).
- **Econometric corridor baseline (`src/evaluation/garch_baseline.py`):**
  - `fit_garch_corridor` (`line 29`) fits `arch_model(..., vol="Garch", p=1, q=1, dist="normal")` with normal `Z_80 = 1.28155` cumulative variance scaling; `compute_garch_corridor_metrics` (`line 128`).
- **Completely ABSENT from `src/`, `scripts/`, `tests/`:**
  - **Kupiec POF test**
  - **Christoffersen independence / conditional coverage test**
  - **Diebold-Mariano (DM) test**
  - **Model Confidence Set (MCS)**
  - **CRPS** (Continuous Ranked Probability Score)
  - **WQL** (Weighted Quantile Loss)

### 3.3 Portfolio Simulation & LoRA / Differentiable Layer Readiness (`scripts/paper_economic_eval.py`)

- **Strict ETO heuristic (`scripts/paper_economic_eval.py:121-263`):**
  - `compute_quantile_snr_signal` (`lines 121-147`): `SNR = q50 / (q90 - q10 + eps)`.
  - `simulate_portfolio_strategy` (`lines 150-263`): Rebalances every `stride=7` bars; selects equal-weighted `Top-K` (`top_k=10`) long/short (`±1/k_eff`) or long-only (`1/top_k` for `q50 > 0`) with linear transaction costs `cost_bps * 1e-4 * turnover`.
  - No convex optimization (Mean-Variance / CVaR / Markowitz), no risk constraints, no differentiable portfolio layer (`cvxpylayers` / `qpth`).
  - Note date-alignment bug in `scripts/paper_economic_eval.py:442-446`: `step_days = d_next_idx - d_curr_idx` indexes a ticker's `prices` array using an index delta computed on the union `sorted_dates` across all tickers, which misaligns if a ticker has missing/extra dates relative to the union calendar.
- **LoRA-adapter & Differentiable Portfolio Layer Readiness (`R3.4`):**
  - **Architecture:** `TimeXerHierarchicalMLP` cleanly isolates `self.head` (`QuantileHead`) from the 3-layer hierarchical backbone (`layer1..layer3`), and `QuantileHead`'s `torch.sort` is sub-differentiable. Adding LoRA adapters on top of a frozen backbone/quantile head is structurally feasible.
  - **Blockers for end-to-end differentiable portfolio optimization:**
    1. `conformal.py` ACI uses non-differentiable NumPy/SciPy (`norm.ppf`, hard indicator `err_t`) in a sequential loop; a differentiable conformal/nonconformity layer would have to replace it.
    2. `FNSPIDForecastDataset` + `forecast_collate` (`src/data/collate.py`) yields unaligned `(ticker, end_idx)` samples rather than cross-sectional date panels `[B_dates, N_assets, T, C]` required to compute portfolio weights and realized cross-asset returns in a batch.
    3. `TimeXerHierarchical` layers use `nn.MultiheadAttention` (`in_proj_weight` packed QKV), requiring either packed-QKV LoRA or decomposition into separate Q/K/V linear modules.

---

## 4. `tests/` Audit & Legacy vs Actual Classification

### 4.1 What `tests/` Actually Covers (and Contradictions)

- **Quantile / ACI / Economic Eval tests (Actual):**
  - `tests/test_quantile_forecasting.py`: Tests `QuantileHead` shape/sort/grads, `build_head`, `pinball_loss`, `non_crossing_penalty`, `compute_task_loss(loss_kind="pinball")`, `empirical_coverage`, `tunnel_sharpness`, `winkler_score`, `compute_naive_historical_corridor_metrics`, `TimeXerHierarchicalMLP` quantile forward/backward, and LightGBM `selection_objective="quantile"`.
  - `tests/test_conformal_aci.py`: Tests `apply_adaptive_conformal_inference` step direction, undercoverage widening, 2D support.
  - `tests/test_garch_baseline.py`: Tests `fit_garch_corridor` & `compute_garch_corridor_metrics`.
  - `tests/test_paper_economic_eval.py`: Tests SNR signal, `BacktestMetrics`, `simulate_portfolio_strategy`, table formatting.
  - `tests/test_text_compact.py` & `tests/test_text_series.py`: Test 15D compact text, spherical k-means, next-session binding, decay.
- **Stale / Legacy / Broken tests found by static inspection:**
  - `tests/test_all_4_architectures.py:157-166`: Asserts removed `TimeXerDual` attributes (`model.patch_proj`, `model.g_ts`, `model.layers[0].bridge.alpha_ts`), which no longer exist in `src/models/timexer_dual.py`.
  - `tests/test_capacity_budgets.py:116-119`: Asserts `TimeXerHierarchical` rejects `e_layers=3` with `"exactly two layers"`, contradicting `src/models/timexer_hierarchical.py:185-188` (`e_layers == 3`).
  - `tests/test_model_tokens.py:52-53, 87-144`: Asserts `isinstance(model.text_token, nn.Parameter)` (now a `@property` slice of `en_embedding.glb_tokens`) and instantiates `TimeXerHierarchical(..., e_layers=2)` (now raises `ValueError`).
  - `tests/test_losses.py`: Tests only legacy MSE/Huber/directional/correlation losses (line 78 explicitly asserts `loss_kind="quantile"` raises `ValueError`).
  - `tests/test_metrics.py`: Tests only `mse`, `mae`, `directional_accuracy`.

### 4.2 Legacy vs Actual Classification Table (`src/` and `tests/`)

| Category | Modules / Files | Evidence |
|---|---|---|
| **Actual (Active Distributional & ETO Pipeline)** | `src/training/train.py`, `src/train.py`, `src/models/timexer_hierarchical_mlp.py`, `src/models/timexer_hierarchical.py`, `src/models/heads.py`, `src/models/losses.py` (pinball/non-crossing), `src/models/outputs.py`, `src/evaluation/conformal.py`, `src/evaluation/metrics.py`, `src/evaluation/garch_baseline.py`, `src/evaluation/plot_inference.py`, `src/data/dataset.py`, `src/data/collate.py`, `src/data/text_compact.py`, `src/data/text_series.py`, `src/data/embeddings.py`, `src/data/selective_norm.py`, `src/data/selected_pipeline.py`, `src/data/walk_forward.py`, `src/data/paths.py`, `src/features/technical.py`, `src/features/selection.py`, `scripts/precache_fnspid_news.py`, `scripts/prepare_selected_data.py`, `scripts/eval_saved_predictions.py`, `scripts/paper_economic_eval.py` | Active `c1_hierarchical_mlp_quantile` + `dual_ts` + 15D compact text + ACI + ETO economic eval path. Note: `src/features/selection.py` (`TreeSHAP` LightGBM) is still actively wired into `prepare_selected_data.py` and `fnspid_dual_ts`, even though it deviates from the target theory (orthogonal 4-group basis + SPY/VIX). |
| **Actual Tests** | `tests/test_quantile_forecasting.py`, `tests/test_conformal_aci.py`, `tests/test_garch_baseline.py`, `tests/test_paper_economic_eval.py`, `tests/test_text_compact.py`, `tests/test_text_series.py`, `tests/test_timexer_hierarchical.py`, `tests/test_timexer_dual.py`, `tests/test_hierarchical_mlp_and_fft_selection.py`, `tests/test_scale_penalty.py`, `tests/test_penalties_and_deltas.py`, `tests/test_becker_features.py`, `tests/test_causal_features.py`, `tests/test_selective_norm.py`, `tests/test_selected_pipeline.py`, `tests/test_walk_forward.py`, `tests/test_walk_forward_dataset.py`, `tests/test_dataset_protocol.py`, `tests/test_plot_inference.py` | Align with active `TimeXerHierarchical`/`MLP`/`QuantileHead`, `dual_ts`, selective norm, walk-forward, ACI, GARCH, and economic eval. |
| **Legacy / Point-Only / Superseded (`src/` & `scripts/`)** | `src/models/timexl_a.py`, `src/models/timexer_b.py`, `src/models/timexer_c0.py`, `src/models/timexer_c1.py`, `src/models/timexer_c1_compact.py`, `src/models/timexer_selected.py`, `src/models/timexer_factored.py`, `src/models/timexer_inverted.py`, `src/models/timexer_late_fusion.py`, `src/models/timexer_plain.py`, `src/models/timexer_dual.py`, `src/models/head.py` (`ForecastHead`), `src/models/prototypes.py`, `src/models/timexl_integration.py`, `src/models/ablate.py`, `src/explain/*` (`bank.py`, `faithfulness.py`, `h3.py`, `projection.py`, `run.py`), `src/evaluation/ablation.py`, `src/evaluation/ablation_table.py`, `scripts/precache_text_embeddings.py` (768D-only series), `scripts/load_fnspid.py`, `scripts/download_fnspid.py` | Earlier A/B/C0/C1/40D/MSE ablation & TimeXL prototype H3 faithfulness phases; all `ForecastHead`/`FlattenHead` models remain point-forecast `[B, H]`; `ablation.py`/`ablation_table.py`/`faithfulness.py` report only `mse`/`mae`; `dlinear.py` is a point-forecast sanity control. |
| **Stale / Legacy (`tests/`)** | `tests/test_all_4_architectures.py`, `tests/test_capacity_budgets.py`, `tests/test_model_tokens.py`, `tests/test_timexer_b.py`, `tests/test_timexer_c1.py`, `tests/test_timexer_selected.py`, `tests/test_c1_compact.py`, `tests/test_forecast_head.py`, `tests/test_fusion_invariants.py`, `tests/test_timexer_backbone.py`, `tests/test_prototypes.py`, `tests/test_losses.py`, `tests/test_metrics.py`, `tests/test_feature_overrides.py`, `tests/test_per_window_norm.py`, `tests/test_coverage_loader.py` | Cover legacy A/B/C0/C1, `ForecastHead`, prototypes, MSE losses, or contain broken assertions against refactored `TimeXerDual`/`TimeXerHierarchical`. |
