# ADR-009: HTQF Residual Head, Scale-Normalized CRPS Loss, Full-History GJR Anchor, HAR Range-Vol, and Sparse Cross-Sectional Attention

- **Date:** 2026-12-04
- **Status:** Accepted
- **Sprint:** Sprint 4.8 (Parametric Heavy-Tailed Residual Quantile Head, Scale-Normalized CRPS Loss, HAR Range-Vol & Cross-Sectional Attention)

## Context
Sprint 4.7 resolved all four runtime and calibration defects (`timexer_c1` `+5332.76 -> -2.3408`, `patchtst_qr` `+28.20 -> -2.559`, `timexer_d1` `3/3` finite folds, `0` crashes) across 40 neural + 15 econometric runs (`seed=42`), yet **no neural model beat `gjr_garch` (`raw_crps=0.02288`, `cal_crps=0.02295`) or `gjr_garch_frozen` (`0.02289` / `0.02295`)** on `CRPS`, and `raw_crps` regressed across every neural architecture relative to Sprint 4.6 (`timexer_m1`: `0.02296 -> 0.02311`, `RAW Holm DM p=0.0391` at `h=1`). Five structural causes were diagnosed:
1. **Truncated 96-bar pooled `gjr_ewma` cold-start & zero-drift denormalization:** Resetting `v_curr = var_bar` every 96 bars with pooled `(alpha, gamma, beta)` distorted Fold 3 (`2023`, `timexer_m1 raw_crps=0.02115` vs `gjr_garch_frozen=0.02035`), while `zero_drift_denorm=true` discarded unconditional Train drift $h\hat{\mu}_i^{\text{train}}$.
2. **Loss-metric & heteroskedastic gradient mismatch:** `8/15` quantiles lie at $\tau \le 0.10$ with uniform `1/15` pinball weights in raw return units, whereas `CRPS` weights quantiles by trapezoidal $\Delta\tau$ (core `{0.25, 0.50, 0.75}` ~65% mass) and raw errors amplify $h=10$ & crisis windows by `10–15x` over $h=1$.
3. **Over-parameterized 150-output unconstrained linear head (`115k` params in `self.head` alone):** Independently fitting 15 quantiles over ~1,200 correlated days overfits extreme tail noise.
4. **Patching `P=16` blurs lag-1 range volatility & independent ticker flattening:** High-frequency intraday `parkinson_vol` / `gk_vol` shocks were blurred inside 16-day patches, and `forward_panel` processed `B_dates * N` tickers independently without cross-sectional interaction.
5. **Default `score_scale_mode="spread"` regression:** Adaptive spread-scaling degraded `cal_crps`, `cal_wql`, `cal_fz0`, `cal_winkler`, and `dq_h1` for both `timexer_m1` and `gjr_garch_frozen` relative to `score_scale_mode="none"`.

## Decision
Implemented four disjoint DAG tasks across two waves on `feat/phase2-timexer`:

1. **Full-History Causal Per-Ticker GJR Anchor & Explicit HAR Range-Vol (`t1-full-history-gjr-anchor-and-har`, `src/data/selective_norm.py`, `src/data/panel_dataset.py`):**
   - Added `FrozenGJRAnchorPanel` & `precompute_frozen_gjr_anchor_panel(...)`: fits per-ticker `arch_model(r_train * 100.0, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="skewt")` strictly once on `Train` slice `[:train_end]`, filters conditional variance causally in pure NumPy across full expanding history `[:end_idx]`, computes analytical multi-step `mu_cum` and `sigma_cum`, and calibrates per-ticker HTQF base shape `(m_k, s_k, u_k^{\text{train}}, v_k^{\text{train}})` via `fit_htqf_params_to_quantiles` (`L-BFGS-B`).
   - Added `compute_har_range_vol_panel(...)`: strictly causal `[T_dates, N, 16]` multi-scale HAR averages across `(1, 2, 5, 22)` bars of `[gk_vol, parkinson_vol, |r|, max(-r, 0)]` normalized by `sigma_train_per_ticker[k]`.
   - Extended `SynchronizedPanelDataset` with `anchor_panel`, `har_features_panel`, and `revin_vol_mode="gjr_garch_frozen"`, emitting `har_features`, `anchor_mu`, `anchor_sigma`, `anchor_gjr_sigma`, `anchor_u_init`, `anchor_v_init`.

2. **Scale-Normalized Trapezoidal `CRPS` Loss (`t2-crps-norm-loss-and-cal-default`, `src/models/quantile_losses.py`):**
   - Added `trapezoidal_quantile_weights` matching `src/evaluation/stage1_scoring.py::trapezoidal_crps` (factor `2.0`, optional left-tail boost `tail_weight` for $\tau \le 0.05$).
   - Added `ScaleNormalizedTrapezoidalCRPSLoss(nn.Module)` normalizing residuals and non-crossing penalties by detached `scale_sigma.clamp_min(sigma_floor)` (`[..., H]`) and averaging evenly across horizons `H`. Updated `Stage1QuantileHuberLoss.forward` to accept optional `scale_sigma` for uniform training-loop invocation.

3. **Parsimonious `HTQFResidualHead` & Sparse Cross-Sectional `C-block` (`t3-htqf-head-har-and-sparse-cs-attn`, `src/models/timexer_qr.py`):**
   - Added `HTQFResidualHead(nn.Module)` (`4,208` head params for `d_model=64`, eliminating `115k` linear head weights; total `timexer_qr_htqf` params `186,622` vs `264,404`): predicts bounded $(\Delta\mu, \Delta\ln\sigma, \Delta u, \Delta v)$ with a zero-initialized final linear layer around `(anchor_mu, anchor_sigma, anchor_u_init, anchor_v_init)`, reproducing `gjr_garch_frozen` at epoch 0 and guaranteeing analytical non-crossing monotonicity without `lambda_cross`.
   - Added `SparseCrossSectionalBlock(nn.Module)` (`C-block` over `[B_dates, N, d_model]`): Pre-LN cross-asset MHA with `is_tradable` key masking, `Max attention` dynamic sparsification (`max_attn_k=0.1` over batch-averaged $\bar{P}$), FFN, and zero-initialized residual gate `cs_gate`.

4. **Wiring, Default Reset & Sprint 4.8 Ablations (`t4-wiring-configs-and-smoke-integration`):**
   - Reset default `train.calibration.score_scale_mode: none` in `configs/train/default.yaml`.
   - Enabled `use_frozen_gjr_anchor: true` & `anchor_htqf_a: 4.0` in `configs/data/fnspid_stage1.yaml` and created `configs/model/timexer_qr_htqf.yaml` (`mode: M1`, `head_type: htqf_residual`, `use_har_features: true`, `use_cross_sectional_attn: true`, `loss.kind: crps_norm`, `tail_weight: 0.05`).
   - Wired anchor/HAR/tradability tensors & `scale_sigma` in `src/training/train.py`, and registered `timexer_m1_htqf`, `timexer_m1_htqf_no_cs`, `timexer_m1_htqf_no_har`, and `timexer_m1_htqf_pinball` in `scripts/run_stage1_matrix.py`.

## Grounding
- Paper(s):
  - `[models/probabilistic_finance/Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4-5 | Fig. 1, Eqs. (6)-(9)]` (HTQF parametric quantile function, analytical monotonicity, bounded tail shape `(u, v)`)
  - `[models/probabilistic_finance/Reisenhofer_2022_HARNet_Realized_Volatility.pdf | p. 7-8 | Eqs. (15)-(20)]` (causal multi-scale HAR realized/range volatility filters & baseline step-0 initialization)
  - `[models/probabilistic_finance/Zhao_2024_GARCH_NN_Volatility.pdf | p. 4 | Eqs. (4)-(7)]` (causal GARCH anchor with zero-initialized residual controller)
  - `[models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | p. 3 | Eq. (5)]` (integrated pinball / trapezoidal CRPS objective)
  - `[models/probabilistic_finance/Garcia_2026_Low_SNR_Transformers_Benchmarking.pdf | p. 4-5, 7 | Sec. 2.5, 4.2]` (`C-block` cross-sectional attention & `Max attention` dynamic sparsification `K = 0.1`)

## Rejected Alternatives
- **Training unconstrained 150-output linear quantile heads directly on scale-normalized CRPS:** Rejected because independent tail weights (`tau <= 0.05`) still overfit sparse tail events; parameterizing only 4 bounded HTQF residuals cuts head capacity by >95% (`4,208` vs `115k`) and removes quantile crossing structurally.
- **Keep `score_scale_mode="spread"` as Stage 1 calibration default:** Rejected after Sprint 4.7 Runpod empirical evidence showed unscaled CQR+ACI (`none`) beat `spread` on `cal_crps`, `cal_wql`, `cal_fz0`, `cal_winkler`, and `dq_h1` for both neural and econometric models; kept `spread` explicitly selectable via Hydra override.

## Verification Results
- `ruff`: `uv run --with ruff ruff check` across all 12 Sprint 4.8 modified/created files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports` across all 6 Sprint 4.8 modified source/script files -> `Success: no issues found in 6 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `249 passed, 74 deselected in 138.72s`
- `full-pytest`: `uv run pytest -q --tb=short` -> `323 passed, 60 warnings in 133.65s`
- `capped-cli-smoke`: `uv run python -m src.training.train data=fnspid_stage1 model=timexer_qr_htqf model.mode=M1 data.fold=1 ... train.max_train_windows=64 train.epochs=1` -> `status=ok`, `nan_detected=False`, `cal_crps=0.01927`, `cal_fz0=-2.6185`, `cal_fz0_clipped_rate=0.0`

## Consequences
- Stage 1 (`feat/phase2-timexer`) is ready for a Fast Diagnostic Gate (`seed=42`, folds `1–3`) evaluating `timexer_m1_htqf` and its 3 ablations (`no_cs`, `no_har`, `pinball`) head-to-head against `gjr_garch_frozen` & `gjr_garch` (`raw_crps` & `cal_crps`) prior to committing GPU compute to a full 5-seed `Table 5.1` & `Table 5.2` run or Sprint 5 (`Stage 2 SOCP + LoRA`).
