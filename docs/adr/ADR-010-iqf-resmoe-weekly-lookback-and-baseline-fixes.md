# ADR-010: Exact-Anchor IQF Residual Head, RG-ResMoE Soft Regime Routing, Weekly-Aligned Lookback (L=60), and Stage 1 Baseline Fixes

- **Date:** 2026-12-04
- **Status:** Accepted
- **Sprint:** Sprint 4.9 (Exact-Anchor IQF Residual Head, RG-ResMoE Soft Regime Routing, Weekly-Aligned Lookback & Stage 1 Baseline Architecture Fixes)

## Context
Sprint 4.8 (`stage1_oos_s48_gate_s42` & `stage1_oos_s48_gate_clean_s42`, `seed=42`, `48/61` active tickers in OOS `2021–2023`) reached statistical parity with `gjr_garch_frozen` on `CRPS`/`wQL` (`timexer_m1_htqf_no_har`: `raw_crps=0.022896`, `cal_crps=0.022939` vs `gjr_garch_frozen`: `0.022893 / 0.022935`), yet exhibited **Anchor Hugging** (Epoch-1 early stopping / ~0% neural lift) and **`CAL winkler` MCS elimination** (`p=0.039` at `h=1`, `p=0.090` at `h=5`). A full codebase + literature audit isolated eight concrete causes:
1. **91.7% encoder output discarded:** `head_type="htqf_residual"` passed only `g_last` (`[B, 64]`), discarding all `N_p` patch tokens `P^L_en` and starving final-layer patch `norm3 + ffn` of gradients.
2. **Shared `LayerNorm(84)` over `[g_feat, regime_stats, har_features]`:** Direct concatenation of nonstationary `HAR` and `regime_stats` rescaled `g_feat` and degraded Fold 2 (`2022` bear market: `0.02885` vs `0.02858`), contradicting Ye (2026) Table 4.
3. **Rigid 4-parameter HTQF + L2 Skew-$t$ approximation bias:** `fit_htqf_params_to_quantiles` distorted `tau=0.05, 0.95` and coupled the 90% Winkler interval to extreme `FZ0` tails.
4. **Filter mismatch:** `configs/data/fnspid_stage1.yaml` kept `revin_vol_mode: gjr_ewma` (96-bar cold-start) while feeding `anchor_*` and loss `scale_sigma` from full-history `FrozenGJRAnchorPanel`.
5. **Hybrid Post-LN / Pre-LN + dense `Linear(L, D)` exogenous overfitting** and **shuffled cross-batch `p_bar` hard thresholding without asset embeddings** in `SparseCrossSectionalBlock`.
6. **Stage 1 baseline configuration defects:** `PatchTSTQR` and `iTransformerQR` ran `_channel_instance_norm` (`use_instance_norm: true`), erasing Selective RevIN scale on `parkinson_vol`, `gk_vol`, `RSI/%B`, and `VIX`; `DLinearQR` (`individual: false`) imposed a rank-1 shared temporal filter across heterogeneous variates.
7. **Aggressive head LR (`1e-3`) & misaligned lookback (`L=96`):** `lr=1e-3` overshot the econometric anchor on Epoch 1–2, while `lookback_T=96` carried stale ~4.5-month regime noise instead of NYSE 5-day trading-week alignment (`L=60`, `P=10, S=5`).

## Decision
Implemented four disjoint DAG tasks across two waves on `feat/phase2-timexer`:

1. **Exact Skew-$t$ Anchor, Backcast Parity & Filter Sync (`t1-exact-skewt-anchor-and-filter-sync`, `src/data/selective_norm.py`, `src/data/panel_dataset.py`, `configs/data/fnspid_stage1.yaml`):**
   - Extended `FrozenGJRAnchorPanel` with `anchor_gjr_mu` (`[T, N, H]`, exact `h * mu_k`) and `anchor_z_q` (`[N, Q]`, exact strictly non-decreasing train-fitted Skew-$t$ `ppf`, `0.0` L2 approximation error), plus exact `arch` `0.94**j` residual backcast initialization (`~1e-8` float32 forecast parity with `econometric_runner`), keeping legacy HTQF fields intact.
   - Emitted `anchor_gjr_mu` and `anchor_z_q` from `SynchronizedPanelDataset.__getitem__` and synchronized `configs/data/fnspid_stage1.yaml` to `revin_vol_mode: gjr_garch_frozen`.

2. **Pre-LN Backbone, TiDE+MASTER Covariates & `IQFResidualMoEHead` (`t2-timexer-iqf-resmoe-and-backbone`, `src/models/timexer_qr.py`):**
   - Enforced strict patch divisibility `(seq_len - patch_len) % patch_stride == 0` in `TimeXerQR.__init__` and standardized `_TimeXerEncoderBlock` to consistent **Pre-LN** across all four sublayers (`M3 == M1` at `text_gate=0` preserved).
   - Added `_TiDEMarketExogenousEncoder` (`exo_embed_mode="tide_gate"`): zero-initialized MASTER market-guided softmax feature gating from macro (`SPY`/`VIX`) statistics + low-rank TiDE bottleneck & causal recency-weighted pooling.
   - Added `enc_pool_proj` over `[P^L_last, P^L_mean, G^L]` -> `h_enc [B, d_model]` so all `N_p` patch tokens receive direct gradients.
   - Implemented `IQFResidualMoEHead` (`head_type="iqf_resmoe"`): `K = 4` zero-init residual experts taking **only** stationary `h_enc`, combined via a modality-isolated soft softmax regime router over `(LN_h(h_enc), LN_reg(regime_stats), LN_har(har_features))` to modulate median shift and `Q - 1` positive log-increments around exact `q_anchor = anchor_gjr_mu + gjr_cum_sigma * anchor_z_q` (`0.000000` epoch-0 error, `0.00%` crossings, decoupled Winkler body vs `FZ0` tails), plus `TimeXerQR.compute_aux_loss` (`alpha_res * res_l2 + lambda_lb * lb_loss`).
   - Added optional `nn.Embedding(max_assets, d_model)` asset identity embeddings and pure per-date soft cross-stock attention (`max_attn_k=0.0`) to `SparseCrossSectionalBlock` (disabled by default in `timexer_qr_iqf.yaml`).

3. **Stage 1 Baseline Fixes & Weekly-Aligned Patching (`t3-neural-baselines-fixes-and-configs`, `src/models/baselines_neural.py`, `configs/model/*.yaml`):**
   - Enforced `(seq_len - patch_len) % patch_stride == 0` in `PatchTSTQR.__init__`, disabled double normalization (`use_instance_norm: false`) in `patchtst_qr.yaml` and `itransformer_qr.yaml`, wired `${data.patch_len}` / `${data.patch_stride}` interpolation in `patchtst_qr*.yaml`, and enabled `individual: true` in `dlinear_qr.yaml` (plus `build_model` defaults for `*_timemmd`).

4. **Decoupled Head Optimizer, Aux Loss Wiring & Sprint 4.9 Matrix (`t4-wiring-iqf-configs-matrix-and-smoke`, `src/training/train.py`, `configs/train/default.yaml`, `configs/model/timexer_qr_iqf.yaml`, `scripts/run_stage1_matrix.py`):**
   - Added `head_lr_mult: 0.15` (`1.5e-4` on `iqf_head`/`htqf_head`/`enc_pool_proj` vs `1e-3` backbone), wired `anchor_gjr_mu`, `anchor_z_q`, and `compute_aux_loss` in `train.py`, and registered `timexer_m1_iqf_L60`, `timexer_m1_iqf_L96`, and `timexer_m1_iqf_L60_no_har` in `scripts/run_stage1_matrix.py`.

## Grounding
- Paper(s):
  - `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]` (Incremental Quantile Functions for non-crossing quantile flexibility)
  - `[models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | p. 3, 5 | Eqs. (4)-(7), Table 4]` (`RG-ResMoE` gate-only regime integration, zero-init experts, residual shrinkage + load-balance loss)
  - `[models/TSmodels/TimeXer.pdf | p. 6 | Eq. (8)]` (joint `[P^L_en, G^L_en]` forecasting representation)
  - `[models/architecture_audit/Das_2023_TiDE_Time_Series_Dense_Encoder.pdf | p. 4-5 | Eq. (3)]` (low-rank per-step covariate projection)
  - `[models/architecture_audit/Li_2024_MASTER_Market_Guided_Stock_Transformer.pdf | p. 3-4]` (market-guided feature gating & per-date inter-stock attention)
  - `[models/probabilistic_finance/Garcia_2026_Low_SNR_Transformers_Benchmarking.pdf | p. 4 | Sec. 2.5]` (learnable per-asset embeddings)
  - `[models/nonstationarity/Role_of_RevIN_Berthelier_2026.pdf | p. 4-5, 9 | Table 1, App. B]` (Selective RevIN preservation without redundant instance normalization)

## Rejected Alternatives
- **Appending `regime_stats` and `har_features` directly into expert MLP inputs:** Rejected per Ye (2026) Table 4 (`MLP-L(+z)` collapsed `30/30` seeds and degraded OOS IC) and Sprint 4.8 Fold 2 evidence (`timexer_m1_htqf` `0.02885` vs `no_har` `0.02858`).
- **Hard top-1 expert routing or cross-batch `p_bar` attention thresholding across shuffled dates:** Rejected because hard routing introduces non-differentiable regime discontinuities and batch-level `p_bar` mixes unrelated historical regimes when `shuffle=True`.

## Verification Results
- `ruff`: `uv run --with ruff ruff check` across all Sprint 4.9 modified/created files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports` across all 6 Sprint 4.9 modified source/script files -> `Success: no issues found in 6 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `271 passed, 74 deselected in 144.16s`
- `full-pytest`: `uv run pytest -q --tb=short` -> `345 passed, 68 warnings in 142.63s`
- `capped-cli-smoke`: `uv run python -m src.training.train data=fnspid_stage1 model=timexer_qr_iqf model.mode=M1 data.lookback_T=60 data.patch_len=10 data.patch_stride=5 ... train.max_train_windows=64 train.epochs=1` (`189,019` params) -> `status=ok`, `nan_detected=False`, `cal_crps=0.01909`, `cal_fz0=-2.6186`, `cal_fz0_clipped_rate=0.0`

## Consequences
- Stage 1 (`feat/phase2-timexer`) is ready for the 1-seed (`seed=42`, folds `1–3`) Sprint 4.9 Fast Diagnostic Gate (`timexer_m1_iqf_L60`, `timexer_m1_iqf_L96`, `timexer_m1_iqf_L60_no_har`, plus fixed neural baselines) with explicit pass criteria: strictly beating `gjr_garch_frozen` on OOS `cal_crps`/`cal_wql` **and** remaining inside `CAL winkler` MCS on `h=1, 5, 10` before launching 5-seed `Table 5.1`/`5.2` runs.
