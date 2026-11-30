# ADR-002: Stage 1 Core Implementation and Group B Legacy Archival

- **Date:** 2026-12-01
- **Status:** Accepted
- **Sprint:** Sprint 1 *(Note: `ADR-001` is assigned to `docs/adr/ADR-001-paper-pipeline-setup.md`.)*

## Context
Following `AUDIT_REPORT_2026-11-21.md`, the codebase remained coupled to early MSE/MAE prototypes (`A/B/C0/C1`, `TimeXL`, `src/explain/*`, `TreeSHAP`, `rFFT`), a P0 stub default in `configs/data/fnspid_dual_ts.yaml` (`paper_fold1_signature_30ts.json`), UTC-midnight news truncation without fold-isolated caching, and a `Q=3` `QuantileHead` that ran `torch.sort` inside training `forward()`. Meanwhile, `Articles/text/Драфт_отчета_v6.md` and `Articles/text/Диплом_v2.md` finalized the Stage 1 specification: synchronized panel `(B_dates, 61, L=96, C)`, `H=10`, `Q=15` left-skewed quantiles, 4-group orthogonal basis + `SPY`/`VIX` outside `Selective RevIN`, `16:00 America/New_York` Next-Session Binding + `Gated Attention MIL`, and `TimeXer-QR` trained with `Quantile Huber Loss` (`delta=1e-3`) + inference-only Chernozhukov rearrangement.

## Decision
1. **Group B Archival & Stage 1 Configs (`t1-legacy-cleanup-and-configs`):**
   - Moved 35 legacy modules/configs/tests (`src/evaluation/ablation.py`, `src/explain/*`, `src/features/selection.py`, `src/data/selected_pipeline.py`, `scripts/prepare_selected_data.py`, `src/models/{timexer_dual,timexer_backbone,prototypes,timexl_integration,dlinear,timexl_a,timexer_b,timexer_c0,timexer_c1,timexer_c1_compact,timexer_selected,timexer_factored,timexer_inverted,timexer_late_fusion,timexer_plain,head,fft_patch,timexer_hierarchical,timexer_hierarchical_mlp}.py`, `configs/model/a.yaml`, `configs/explain/default.yaml`, and 5 obsolete tests) via `git mv` into `archive/legacy_sprint1/` with `archive/legacy_sprint1/MANIFEST.md`.
   - Fixed `configs/data/fnspid_dual_ts.yaml` to point to `data/signatures/paper_fold${data.fold}_signature_volatility_30ts.json`, added `configs/data/fnspid_stage1.yaml` (`L=96, P=16, S=8, H=10, purge=9, embargo=14, N=61` excluding `UNH`/`VZ`) and `configs/model/timexer_qr.yaml` (`Q=15`, `quantile_huber`), and updated `configs/config.yaml`.
2. **Synchronized Panel, 4-Group Basis & Selective RevIN (`t2-panel-data-basis-revin`):**
   - `src/features/orthogonal_basis.py`: `compute_orthogonal_basis` -> `(endo_df [T, 3], exo_tech_df [T, 12])` (with `downside_semivar_20d` & `neg_ret_ewma_vol`, zero `TreeSHAP`/`rFFT`) and `compute_macro_exogenous` -> `exo_macro_df [T, 7]` (`SPY`/`VIX`).
   - `src/data/selective_norm.py`: `RobustExoScaler` (train-only median/IQR for stationary + `vix_log_level`) and `selective_revin_stage1` (per-window `mu, sigma` computed only on `log_ret_1d`; endogenous vol channels scaled by `sigma` without centering; `x_exo` untouched).
   - `src/data/walk_forward.py` & `src/data/panel_dataset.py`: `stage1_walk_forward_splits` (4-stage `Train / Val-1 / Val-2 / Test` with `purge=9, embargo=14`) and `SynchronizedPanelDataset` yielding `[B_dates, N, L, 3]`, `[B_dates, N, L, 19]`, `y [B_dates, N, H]`, `revin_mu/sigma [B_dates, N]`, `is_tradable [B_dates, N]`.
3. **Text Branch (`t3-text-branch-gated-mil`):**
   - `src/data/news_binding.py` & `src/data/text_series.py`: DST-aware `bind_news_to_sessions` (`16:00 America/New_York`, `NewsBag(t) = (Close(t-1), Close(t)]`) and fold-isolated `fold_text_cache_path` (`_fold{f}`).
   - `src/models/text_mil.py`: `FinBERTLayerMixer` (`layer11` / `scalar_mix`) -> `Bottleneck(768 -> d_bot, LN, GELU, Dropout)` -> `GatedAttentionMILTextEncoder` -> `[B, L, 17]` (`16D` + `ln(1 + MsgVol)`), with exact `s_empty = 0` on zero-news days.
4. **TimeXer-QR & Quantile Huber Loss (`t4-timexer-qr-and-quantile-loss`):**
   - `src/models/quantile_losses.py`: `STAGE1_QUANTILES` (`Q=15`), `quantile_huber_loss` (`delta=1e-3`), `non_crossing_penalty_general`, `Stage1QuantileHuberLoss`.
   - `src/models/timexer_qr.py`: flat `TimeXerQR` (`M0`/`M1`/`M3`, `P=16, S=8 -> N_p=11`, `H=10, Q=15`, diffusion denormalization `h*mu + sqrt(h)*sigma*q_tilde`, and `torch.sort` strictly under `if not self.training:`).

## Grounding
- Spec: `Articles/text/Драфт_отчета_v6.md` (§3.1–3.3), `Articles/text/Диплом_v2.md` (§5.1.1–5.1.2).
- Papers (`pdf-rag`): `[models/TSmodels/TimeXer.pdf | p. 4–6 | Eq. (2)–(8)]`, `[models/multimodal/Ilse_2018_Attention_MIL.pdf | p. 4 | Eq. (9)]`, `[models/TSmodels/Chernozhukov_2010_Noncrossing_correct.pdf | p. 5 | Eq. (2.1)–(2.2)]`, `[models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | p. 5, 8]`, `[models/TSmodels/2308.04791v2.pdf | p. 5 | §3.4]`, `[models/text/FinBERT_Araci_2019.pdf | p. 4 | §3.1.5]`, `[data/fnspid.pdf | p. 5 | Table 2]`.

## Rejected Alternatives
- **`TreeSHAP` + `rFFT` feature selection:** Rejected due to tree-vs-attention inductive bias mismatch and fold selection instability; replaced by the fixed 4-group orthogonal basis + `SPY`/`VIX`.
- **Applying per-window RevIN to `SPY`/`VIX`:** Rejected because per-window normalization erases absolute crisis regime levels in `ln(VIX)`.
- **Softplus increments / training-time `torch.sort`:** Rejected because Softplus anchors all 15 quantiles to noisy `tau=0.005`, while training-time `torch.sort` zeroes out `lambda_cross` gradients.
- **UTC midnight truncation & daily mean pooling (`T1`):** Rejected due to post-close leakage (`>16:00 ET`), fold cache collisions, _Wire Flood Bias_, and _Sentiment Cancellation_.

## Verification Results
- `ruff`: `uv run --with ruff ruff check ...` on all Sprint 1 source/export/smoke files -> `All checks passed!`
- `mypy`: `uv run --with mypy mypy --ignore-missing-imports ...` on 11 Sprint 1 source/init files -> `Success: no issues found in 11 source files`
- `smoke-test`: `uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `22 passed, 74 deselected in 2.33s`
- `full-pytest`: `uv run pytest -q --tb=short` -> `96 passed, 17 warnings in 5.59s`
- `e2e-integration`: 1-batch synthetic `SynchronizedPanelDataset` (`B_dates=2, N=4, L=96, H=10`) + `GatedAttentionMILTextEncoder` + `TimeXerQR.forward_panel(mode="M3")` + `Stage1QuantileHuberLoss` (`valid_mask=is_tradable`) -> finite loss (`0.178736`), finite non-zero gradients on both `GatedAttentionMILTextEncoder` (`0.0003`) and `TimeXerQR` (`1.7466`).

## Consequences
- Stage 1 data/features, text MIL, and `TimeXer-QR` core modules are cleanly decoupled and verified with zero legacy `TreeSHAP`/`rFFT`/MSE clutter.
- Sprint 2 can immediately build on these frozen tensor contracts to implement asymmetric $h$-lagged `CQR + ACI`, Stage 1 proper scoring rules and econometric backtesting tests, Stage 1 baselines, and full `src/training/train.py` wiring.
