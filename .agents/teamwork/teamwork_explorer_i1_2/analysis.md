# Iteration-1 Explorer 2 Analysis: Walk-Forward Reconciliation, R2 Nodes 1–5 Snippets & Articles/notes Listing

## 1. Walk-Forward Dates Reconciliation (`walk_forward.py` vs `request.md` / `report.md`)

### Summary of Discrepancy
- **Explorer 1 (correct on actual execution):** Code in `src/data/walk_forward.py` and `src/data/dataset.py` uses **full calendar years**:
  - Fold 1: Train `2015-01-01..2019-12-31`, Val `2020-01-01..2020-12-31`, Test `2021-01-01..2021-12-31`
  - Fold 2: Train `2015-01-01..2020-12-31`, Val `2021-01-01..2021-12-31`, Test `2022-01-01..2022-12-31`
  - Fold 3: Train `2015-01-01..2021-12-31`, Val `2022-01-01..2022-12-31`, Test `2023-01-01..2023-12-31`
- **Explorer 3 (saw handoff prose):** `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/request.md:15-17` (and `77, 88, 99`) and `report.md:31, 67, 72, 77` label the folds as half-year splits (`Val 2021-01–2021-06 | Test 2021-07–2021-12` / `2021 H2`, `2022 H2`, `2023 H2`).

### Direct Verification Proof
1. **`src/data/walk_forward.py:5-7, 52-65`**:
```python
DEFAULT_FOLDS: tuple[WalkForwardFold, ...] = (
    WalkForwardFold(
        1,
        *_bounds("2015-01-01", "2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31"),
    ),
    WalkForwardFold(
        2,
        *_bounds("2015-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    ),
    WalkForwardFold(
        3,
        *_bounds("2015-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ),
)
```
There is no half-year (`H1`/`H2`) slicing logic anywhere in `src/data/walk_forward.py` (173 lines).

2. **`src/data/dataset.py:856-868`**:
```python
    fold_cfg = cfg.data.get("fold", None)
    if fold_cfg is not None and int(fold_cfg) in (1, 2, 3):
        fold_id = int(fold_cfg)
        from src.data.walk_forward import DEFAULT_FOLDS, EMBARGO_BARS

        wf_fold = DEFAULT_FOLDS[fold_id - 1]
        train_start = _as_naive_day(wf_fold.train_start)
        train_end = _as_naive_day(wf_fold.train_end)
        val_start = _as_naive_day(wf_fold.val_start)
        val_end = _as_naive_day(wf_fold.val_end)
        test_start = _as_naive_day(wf_fold.test_start)
        test_end = _as_naive_day(wf_fold.test_end)
        embargo = int(cfg.data.get("embargo", EMBARGO_BARS))
```
When `data.fold` is `1`, `2`, or `3`, `build_datasets` unconditionally reads `DEFAULT_FOLDS[fold_id - 1]`.

3. **Signature JSON files actually passed in `report.md:114` (`data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json:5-8`):**
- Fold 1: `"fold_id": 1, "train_start": "2015-01-01", "train_end": "2019-12-31", "val_start": "2020-01-01"`
- Fold 2: `"fold_id": 2, "train_start": "2015-01-01", "train_end": "2020-12-31", "val_start": "2021-01-01"`
- Fold 3: `"fold_id": 3, "train_start": "2015-01-01", "train_end": "2021-12-31", "val_start": "2022-01-01"`
Notice how even the TreeSHAP volatility signatures used in those runs had `train_end` at `2019-12-31`, `2020-12-31`, `2021-12-31` and `val_start` at `2020-01-01`, `2021-01-01`, `2022-01-01`—exact full-year boundaries matching `DEFAULT_FOLDS`!

4. **Both GARCH and TimeXer runs in `report.md` used `DEFAULT_FOLDS`:**
- `report.md:6`: `tested_ref: feat/phase2-timexer@16b121b71150e4d6ad9ef12d2b4a359a45553179` (which is the commit that added `src/data/walk_forward.py` — confirmed via `git log -n 5 --oneline -- src/data/walk_forward.py src/data/dataset.py`).
- `report.md:106`: `uv run python -m src.evaluation.garch_baseline --ticker-set paper --fold $f --device cpu`, which in `src/evaluation/garch_baseline.py:272-278` overrides `data.fold={args.fold}` and calls `build_datasets(cfg)`.
- `report.md:112-115`: `uv run python -m src.training.train data=fnspid_dual_ts model=c1_hierarchical_mlp_quantile data.fold=$f data.signature_path=data/signatures/paper_fold${f}_signature_volatility_30ts.json ...`, which also calls `build_datasets(cfg)`.

5. **Conclusion on Discrepancy:** `request.md:15-17` described an intended half-year split (`Val 21H1 / Test 21H2`, `22H1/22H2`, `23H1/23H2`), and `report.md:31` copied those `2021 H2 / 2022 H2 / 2023 H2` table headers (which then propagated into `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md:64`). However, the **actual code executed** (`src/data/walk_forward.py` + `src/data/dataset.py` + `data/signatures/paper_fold*_signature_volatility_30ts.json`) evaluated **full-year Val/Test splits (`2020/2021`, `2021/2022`, `2022/2023`)** with purge `H - 1 = 6` and embargo `14` bars.

---

## 2. Exact Verified Artifacts & Code Snippets for R2 Nodes 1–5

### Node 1: Experiment & Data Configs
1. **`configs/config.yaml:1-26`** (root Hydra defaults: `data: fnspid`, `model: a`, `train: default`, `explain: default`).
2. **`configs/train/default.yaml:1-31`** (`seed: 42`, `epochs: 20`, `lr: 0.001`, `weight_decay: 0.0001`, `patience: 5`, `val_metric: "mse"`, `ticker_set: dev`).
3. **`configs/model/c1_hierarchical_mlp_quantile.yaml:1-46`** (full file):
```yaml
# TimeXerHierarchicalMLP with Multi-Quantile Pinball Loss for Distributional LTSF.
# Models uncertainty corridors [q_0.10, q_0.50, q_0.90] on forecast horizon H=7.
name: c1_hierarchical_mlp_quantile
variant: timexer_hierarchical_mlp
target_mode: delta

train:
  val_metric: pinball   # Оптимизация чекпоинта по multi-quantile pinball loss
  patience: 7

fusion:
  kind: c1_hierarchical
  text_at_head: false
  text_to_patches: false
  text_as_exogenous: true
  global_to_patch: true

d_model: 64
n_heads: 4
e_layers: 3
d_ff: 256
dropout: 0.1
text_dim: 15
n_features: null
n_ts_features: 30
fft_mode: bridge

use_prototypes: false
n_prototypes: 10
d_min: 0.5

head:
  type: quantile
  hidden: 128
  dropout: 0.1
  quantiles: [0.1, 0.5, 0.9]

loss:
  kind: pinball
  lambda_cross: 1.0
  lambda_c: 0.0
  lambda_e: 0.0
  lambda_d: 0.0
  gamma_dir: 0.0
  alpha_corr: 0.0
  beta_scale: 0.0
```
4. **Data inheritance chain:** `fnspid_dual_ts` -> `fnspid_selective` -> `fnspid_compact` -> `fnspid`:
- **`configs/data/fnspid.yaml:8-28, 30-131`**:
  - `lookback_T: 60`, `patch_len: 12`, `patch_stride: 6`, `horizon: 7`, `features: [close, volume, open, high, low]`, `target: close`, `target_mode: level`, `normalize: per_window`, `fold: 3`
  - `split`: `train_start: "2015-01-01"`, `train_end: "2021-12-31"`, `val_start: "2022-01-01"`, `val_end: "2022-12-31"`, `test_start: "2023-01-01"`, `test_end: "2023-12-31"`
  - `tickers`: `dev` (15 tickers, lines 31–46), `paper` (61 tickers, lines 47–110)
  - `text`: `encoder: FinLang/finance-embeddings-investopedia` (line 116), `dim: 768` (line 118), `article_field: Lsa_summary`, `daily_agg: mean`, `missing_policy: decay`, `decay_lambda: 0.03`, `window_agg: recency_weighted`
- **`configs/data/fnspid_compact.yaml:8-18`**:
  - `features_mode: ohlcv_compact_text`, `features: [close, volume, open, high, low]`, `normalize: per_window`, `text_compact_cache_dir: ${data.root}/cache/text_compact`, `text: {enabled: true, dim: 15, compact: true}`
- **`configs/data/fnspid_selective.yaml:8-10`**:
  - `normalize: selective`, `patch_stride: 6`
- **`configs/data/fnspid_dual_ts.yaml:4-12`**:
```yaml
defaults:
  - fnspid_selective
  - _self_

name: fnspid_dual_ts
features_mode: dual_ts
features: [close, volume, open, high, low]
signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}
technical_cache_dir: ${data.root}/cache/technical
```
  - **Verified hazard on `fnspid_dual_ts.yaml:11`:** The default `paper_fold1_signature_30ts.json` (`data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json`, 1,105 bytes, 55 lines) contains only `close` + 30 `log_ret_k*` columns (`log_ret_k1..k20` lags/deltas), whereas the actual walk-forward runs overrode `data.signature_path=data/signatures/paper_fold${f}_signature_volatility_30ts.json` (37,707–38,579 bytes).

### Node 2: Feature Generation, Selection & Normalization
- **TreeSHAP selection (`src/features/selection.py:27-31, 57-72`):** `TOP_K = 30`, `LEVEL_COLUMN = "close"`, `CORR_THRESHOLD = 0.85`, `HUBER_DELTA = 0.5`; `select_fold_features(..., selection_objective="huber"|"volatility"|"quantile")` fits LightGBM + TreeSHAP on `train_mask` rows. No `SPY`, `^GSPC`, or `VIX` market index features exist in the pipeline.
- **Selective scaling (`src/data/selective_norm.py:15-30, 44-99`):** `apply_static_and_robust` leaves `LEVEL_COLUMNS = {"close", "open", "high", "low", "vwap"}` raw for per-window RevIN; scales `rsi_*` `(x-50)/50`, `bb_pctb_*` `(x-0.5)*2`, clips `mrd_/cgo_/cfi_` to `[-1, 1]`, copies `CALENDAR_PREFIXES`, and scales `stationary` features by train-row median/IQR.

### Node 3: Text Branch (`text_compact.py` + `text_series.py`)
- **`src/data/text_compact.py:24-38`**:
  - `SENTIMENT_DIM = 5`, `EVENT_DIM = 10`, `COMPACT_DIM = 15`, `DECAY_LAMBDA = 0.03`
  - `FINBERT_MODEL_NAME = "ProsusAI/finbert"`, `FINBERT_LABELS = ("positive", "negative", "neutral")`
  - `COMPACT_COLUMNS = ("sent_pos", "sent_neg", "sent_neu", "sent_polarity", "sent_entropy", "event_p0", ..., "event_p9")`
  - 5D FinBERT probabilities + polarity + Shannon entropy (`sentiment_features`, lines 75–98) + 10D cosine similarities to train-only spherical k-means centroids over 768D `FinLang` embeddings (`fit_spherical_kmeans`, lines 101–120).
- **`src/data/text_series.py:38, 50, 62-84`:**
  - Article timestamps are converted via `pd.DatetimeIndex(pd.to_datetime(article_dates, utc=True)).tz_convert(None).normalize()` (line 50), and articles in `[day_ns[i-1], day_ns[i])` are **mean-pooled** (`vecs[left:right].mean(axis=0) - mu`, lines 71–72) with no `16:00 America/New_York` exchange-close cutoff, and missing days decay by `exp(-lam)`.
- **`src/data/selected_pipeline.py:38-39`:** `text_compact_cache_path` is `cache/text_compact/{ticker}.parquet` (no fold suffix).

### Node 4: Model Architecture & Loss Functions
1. **`src/models/timexer_hierarchical_mlp.py:18-86`** (full class):
```python
class TimeXerHierarchicalMLP(TimeXerHierarchical):
    """3-layer hierarchical TimeXer with modular forecasting head."""

    def __init__(
        self,
        ...,
        head_type: str = "mlp",
        head_hidden: int = 128,
        head_dropout: float = 0.1,
        head_pool: str = "last",
        fft_mode: str = "bridge",
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        **kwargs,
    ) -> None:
        super().__init__(...)
        del kwargs
        self.head_type = str(head_type)
        self.head_hidden = int(head_hidden)
        self.head_dropout = float(head_dropout)
        self.quantiles = tuple(float(q) for q in quantiles) if quantiles is not None else (0.1, 0.5, 0.9)

        # Build modular forecasting head (MLP regression or multi-quantile tunnel)
        self.head = build_head(
            head_type=self.head_type,
            head_nf=self.head_nf,
            horizon=self.horizon,
            hidden=self.head_hidden,
            dropout=self.head_dropout,
            quantiles=self.quantiles,
        )
```
   - Inherits `TimeXerHierarchical` (`src/models/timexer_hierarchical.py:157-413`), which encodes `ts` via `self.ts_proj = nn.Linear(self.seq_len, d_model)` (line 245) + 6 bridge FFT harmonic tokens via `self.fft_variate_proj = nn.Linear(1, d_model)` (line 250), projects 15D text via `self.text_proj = nn.Linear(self.text_dim, d_model)` (line 246), and runs `_HierarchicalLayer1` (L1: `G_ts <- cross_ts`), `_HierarchicalLayer2` (L2: `G_text <- cross_text`), `_HierarchicalLayer3` (L3: consolidation self-attention).

2. **`src/models/heads.py:46-85, 108-143`** (`QuantileHead` + `build_head`):
```python
class QuantileHead(nn.Module):
    ...
    def __init__(
        self,
        head_nf: int,
        horizon: int,
        hidden: int = 128,
        dropout: float = 0.1,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> None:
        super().__init__()
        ...
        self.net = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.head_nf, self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, self.horizon * self.n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects token sequence [B, N_tokens, d_model] -> [B, horizon, K]."""
        out = self.net(x).view(x.size(0), self.horizon, self.n_quantiles)
        # Гарантия монотонности q_0.10 <= q_0.50 <= q_0.90 вдоль последнего измерения
        out, _ = torch.sort(out, dim=-1)
        return out
```
   - `build_head` (`lines 108-143`) dispatches `"quantile" | "multi_quantile" | "distributional"` -> `QuantileHead`, `"mlp" | "regression"` -> `RegressionHead`, `"linear"` -> `LinearHead`.

3. **`src/models/losses.py:51-106`** (`pinball_loss`, `non_crossing_penalty`, `compute_task_loss`):
```python
def pinball_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> torch.Tensor:
    if pred.dim() == 2:
        pred = pred.unsqueeze(-1)
    losses = []
    for i, tau in enumerate(quantiles):
        err = target - pred[..., i]
        losses.append(torch.max(tau * err, (tau - 1.0) * err))
    return torch.stack(losses, dim=-1).mean()


def non_crossing_penalty(pred: torch.Tensor) -> torch.Tensor:
    """Penalize quantile crossing: q_0.10 > q_0.50 and q_0.50 > q_0.90."""
    if pred.dim() < 3 or pred.size(-1) < 2:
        return pred.new_zeros(())
    diff1 = F.relu(pred[..., 0] - pred[..., 1])
    diff2 = F.relu(pred[..., 1] - pred[..., 2])
    return (diff1 + diff2).mean()
```
   - **Note:** `non_crossing_penalty` hardcodes indices `0, 1, 2` (only checks 3 quantiles), though `QuantileHead.forward` already sorts along `dim=-1`.
   - `compute_task_loss` (`lines 83-106`) handles `loss_kind == "pinball"` by returning `base + float(lambda_cross) * l_cross`.

4. **Verified Training Loop Bugs (`src/training/train.py:607-612, 682-694, 835-853`):**
   - **`NameError` bug (`src/training/train.py:607-612`):**
```python
                    if (
                        str(cfg.model.name) in {"c1_dual", "c1_hierarchical", "c1_hierarchical_mlp"}
                        or "c1_hierarchical" in str(cfg.model.name)
                        or "c1_dual" in str(cfg.model.name)
                        or model_variant in {"timexer_dual", "timexer_hierarchical", "timexer_hierarchical_mlp"}
                    ):
```
     `model_variant` is **never defined** in `run_training` (`variant` is only a local variable inside `build_model` at line 189). For `c1_hierarchical_mlp_quantile`, `"c1_hierarchical" in str(cfg.model.name)` short-circuits to `True`, masking the bug; for any model whose `cfg.model.name` does not match the first three clauses (e.g. `dlinear`, `timexer_plain`, `c1_compact`, `c1_factored`, `c1_inverted`, `c1_late_fusion`, `timexer_selected`, `a`, `b`, `c0`, `c1`), Python evaluates `model_variant` on `n_batches == 0` and raises `NameError`.
   - **Missing `quantiles` in `compute_loss` (`src/training/train.py:682-694`):**
```python
                loss, train_metrics = model.compute_loss(
                    out,
                    y,
                    lambda_c=lambda_c,
                    lambda_e=lambda_e,
                    lambda_d=lambda_d,
                    loss_kind=loss_kind,
                    huber_delta=huber_delta,
                    gamma_dir=gamma_dir,
                    alpha_corr=alpha_corr,
                    beta_scale=beta_scale,
                    lambda_cross=lambda_cross,
                )
```
     `train.py` reads `head_quantiles = tuple(float(q) for q in head_cfg.get("quantiles", (0.1, 0.5, 0.9)))` inside `build_model` (`line 70`), but **never passes `quantiles=...` to `model.compute_loss(...)`** (`lines 682-694`), so `compute_pred_loss` (`src/models/outputs.py:32, 45`) and `compute_task_loss` (`src/models/losses.py:92, 95`) always silently default to `(0.1, 0.5, 0.9)`! Passing a 15-quantile grid in YAML would fail or compute loss only on the first 3 quantiles with `(0.1, 0.5, 0.9)`.
   - **ACI invocation in `train.py:835-853`:**
```python
        if test_preds.dim() == 3 and test_preds.shape[-1] == 3:
            from src.evaluation.conformal import apply_adaptive_conformal_inference

            aci_res = apply_adaptive_conformal_inference(
                test_preds, test_targets, alpha=0.20, gamma=0.005
            )
```
     Only runs when `test_preds.shape[-1] == 3`, with hardcoded `alpha=0.20, gamma=0.005`.

### Node 5: Uncertainty Calibration, Metrics & Portfolio Backtest
1. **`src/evaluation/conformal.py:22-127`**:
```python
    z_nom = float(norm.ppf(1.0 - alpha / 2.0))
    min_alpha, max_alpha = clip_alpha

    calibrated_preds = preds_tensor.clone()
    alpha_t = np.full(H, alpha, dtype=np.float64)
    alphas_history: list[np.ndarray] = []

    for t in range(N):
        alphas_history.append(alpha_t.copy())

        # Dynamic quantile critical value z_t
        z_t = norm.ppf(1.0 - alpha_t / 2.0)
        scale_t = torch.from_numpy(z_t / z_nom).float().to(device)  # [H]
        ...
        q_low_cal = q_med_base - scale_t * (q_med_base - q_low_base)
        q_high_cal = q_med_base + scale_t * (q_high_base - q_med_base)
        ...
        y_t = targets_tensor[t, :]
        err_t = ((y_t < q_low_cal) | (y_t > q_high_cal)).float().cpu().numpy()

        # Update alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)
        alpha_t = np.clip(alpha_t + gamma * (alpha - err_t), min_alpha, max_alpha)
```
   - **Verified discrepancies:**
     - Requires `n_q == 3` (`lines 65-66`).
     - Iterates sequentially across `t in range(N)` over the concatenated multi-ticker dataset (`test_preds` from `test_loader` ordered ticker-by-ticker), so `alpha_t` carries over across ticker boundaries instead of resetting/tracking per ticker (cross-ticker state bleed).
     - Updates `alpha_t` immediately after step `t` using `y_t` (`targets_tensor[t, :]`), ignoring the `H=7`-bar realization delay (`err_t` at horizon `h` is not observable until `t + h`).
     - Uses a Gaussian `norm.ppf` ratio `z_t / z_nom` to rescale quantile half-widths rather than CQR additive nonconformity scores (`max(q_low - y, y - q_high)`).

2. **`src/evaluation/metrics.py:101-150`**: Implements `empirical_coverage`, `tunnel_sharpness`, `winkler_score` (no Kupiec, Christoffersen, Diebold–Mariano, Giacomini–White, MCS, or CRPS).

3. **`scripts/paper_economic_eval.py:121-263, 403-465`**:
   - **SNR heuristic (`lines 121-147`)**:
     ```python
     def compute_quantile_snr_signal(q10, q50, q90, current_price=None, eps=1e-5):
         if current_price is not None and np.mean(np.abs(q50_arr)) > 5.0:
             ...
             numerator = q50_arr - p_arr
         else:
             numerator = q50_arr
         denominator = np.maximum(q90_arr - q10_arr + eps, eps)
         return numerator / denominator
     ```
   - **Rebalance loop (`lines 150-263`)**: Top-K Long-Short (`1/k_eff`, `-1/k_eff`), Top-K Long-Only (`pos_tickers = [tk for tk in sorted_tickers if drifts[tk] > 0.0]; w = 1.0 / float(top_k)` — allocates cash weight to unselected slots when `len(pos_tickers) < top_k`), Equal-Weight Buy & Hold; deducts `cost_rate * turnover` (`cost_bps * 1e-4`, default 10 bps).
   - **Verified `step_days` union-calendar indexing bug (`lines 403-446`)**:
     ```python
     sorted_dates = sorted(list(all_decision_dates_set))
     ...
     rebalance_dates = sorted_dates[::stride]
     ...
     date_to_idx = {d: idx for idx, d in enumerate(sorted_dates)}
     ...
             d_next_idx = date_to_idx[d_next]
             d_curr_idx = date_to_idx[d_curr]
             step_days = d_next_idx - d_curr_idx

             next_pos = min(len(prices) - 1, end_idx - 1 + step_days)
             p_next = float(prices[next_pos])
             realized_return = (p_next - p_curr) / max(p_curr, 1e-6)
     ```
     `date_to_idx` indexes the **union** calendar `sorted_dates` across all tickers, whereas `prices` is a **per-ticker** array indexed by `end_idx`! If any ticker has missing trading days relative to the union calendar, `step_days = d_next_idx - d_curr_idx` is a union-calendar offset added to a per-ticker index `end_idx - 1`, misaligning `p_next` from `d_next`.

---

## 3. Full File Listing of `Articles/notes/` Subdirectories (Verified Timestamps & Roles)

### `Articles/notes/01_forecasting_and_risk/` (8 files)
| File | Last Modified (ISO-8601) | Size (bytes) | 1-Line Role |
|---|---|---|---|
| `Event_driven_prediction_survey.md` | `2026-11-11T18:55:52+03:00` | 98,965 | Survey of event-driven stock prediction from Ding et al. (2014–2016) to MIL, Hawkes, TCN, and GNN alternatives to LLMs. |
| `Анализ_агрегации_новостей_и_дубликатов.md` | `2026-11-11T21:28:28+03:00` | 24,549 | Analysis of daily news aggregation (`text_compact.py`/`text_series.py`), syndication bias duplicates, and filtering methods. |
| `Архитектура_подачи_признаков_в_трансформеры.md` | `2026-10-06T20:01:43+03:00` | 25,900 | Analysis of the 26-feature degradation paradox vs 5 OHLCV / DLinear (`PatchEmbed` rank compression & channel mixing). |
| `Инсайты_текстовой_ветки_Gated_MIL.md` | `2026-11-11T21:19:55+03:00` | 11,615 | Architectural specification justifying Gated Attention MIL (Ilse et al., 2018) over Hawkes/FGM/KG under complexity budget. |
| `Квантильная_регрессия_теория.md` | `2026-11-09T22:27:31+03:00` | 85,746 | Theory of dynamic quantile regression from VaR/ES and CAViaR to monotone rearrangement and multi-horizon quantile networks. |
| `Отчет_Финансы_Квантильное_прогнозирование_и_конформная_калибровка.md` | `2026-11-11T21:39:08+03:00` | 90,350 | Core theory report on multi-horizon multimodal quantile forecasting, exclusion of point-wise transformers, and conformal calibration. |
| `План_разбора_статей_текстовой_ветки.md` | `2026-11-11T19:11:13+03:00` | 22,934 | Structured reading plan of 10 text/event-driven papers (T.1–T.10: MIL, HAN, Adv-ALSTM, SAHP, FAST, HYPHEN, StockNet, REST, HIST, DoubleAdapt). |
| `Спецификация_TS_фичей_и_мультимодального_слияния.md` | `2026-10-08T21:06:42+03:00` | 84,797 | Phase 5 design spec for Selective RevIN, separated TS/Text Cross-Attention, and FFT frequency analysis. |

### `Articles/notes/02_conformal_portfolio/` (4 files)
| File | Last Modified (ISO-8601) | Size (bytes) | 1-Line Role |
|---|---|---|---|
| `Аналитический_отчет_Проблематика_и_перспективы_гладкой_конформной_оптимизации_портфеля.pdf` | `2026-11-09T23:09:18+03:00` | 625,437 | 6-page analytical report on TimeXer + CQR/ACI + smooth conformal portfolio optimization (SOCP, low-rank factor risk, STE, proactive ACI). |
| `Конформный_выбор_портфеля_анализ.md` | `2026-11-09T22:24:27+03:00` | 65,226 | Literature synthesis tracking transition from discrete CPPS (Kato) to continuous E2E CRO, PGD, polyhedral sets, and Conformal Kelly. |
| `Метрики_бэктеста_стратега.md` | `2026-08-02T19:08:29+03:00` | 9,248 | Internal reference defining portfolio backtest metrics (Cumulative Return, Sharpe, Sortino, Calmar, MaxDD) for the Strategist agent. |
| `Теория_и_абляции_гладкой_конформной_оптимизации.md` | `2026-11-11T15:58:32+03:00` | 57,678 | Formal decomposition of 6 mathematical gaps in conformal portfolio optimization, closed-form SOCP solutions, and ablation design. |

### `Articles/notes/03_experiments_and_audit/` (4 files)
| File | Last Modified (ISO-8601) | Size (bytes) | 1-Line Role |
|---|---|---|---|
| `Анализ_SOTA_моделей_и_сравнение_с_DecisionForecast.md` | `2026-10-06T17:56:52+03:00` | 34,932 | Comparative analysis of SOTA point/TSFM models (iTransformer, FT-iTransformer, MOMENT, Chronos) vs DecisionForecast MSE pipeline. |
| `Мощности_и_финансы_калькулятор.md` | `2026-09-05T00:37:24+03:00` | 12,060 | Formula template and compute/VRAM/API budget calculator for GPU experiments. |
| `Протокол_оценки_и_абляции.md` | `2026-11-10T00:45:48+03:00` | 109,923 | Evaluation & ablation protocol for multimodal multi-horizon quantile regression (econometric/DL baselines, CQR/ACI, statistical tests). |
| `Сводная_таблица_экспериментов.md` | `2026-11-07T23:41:34+03:00` | 39,489 | Master experiment registry covering MSE runs (`B1..P11.1`, `dev` sweeps) and QR/Walk-Forward/Backtest runs (`P12.1..P13.1`, §§1.1–1.2). |
