# ADR-011: Unblocking Step-0 Gradients, Low-Rank Residual MoE Head, Epoch-0 Checkpointing, Sigma-Scaled CQR, and Variate Disambiguation

- **Date:** 2026-12-05
- **Status:** Accepted
- **Sprint:** Sprint 4.10 (Unlocking Stage 1 Gradient Flow, Low-Rank Residual Head, Epoch-0 Checkpointing, Sigma-Scaled CQR & Variate Disambiguation)

## Context
Sprint 4.9 (`stage1_oos_s49_gate_s42` & 5-seed `stage1_oos_s49_step2_s{42,123,456,789,2024}` on `48/61` active FNSPID tickers) stabilized `itransformer_qr` (`0.023061 ± 0.000047`) and `dlinear_qr_timemmd`, yet **no neural model beat `gjr_garch_frozen` (`cal_crps=0.0229353`, `cal_wql=0.368637`) or rolling `gjr_garch` (`cal_crps=0.0229284`)**, and every GJR-anchored model (`gjr_garch_frozen`, `htqf_no_har`, `iqf_L60_no_har`, `iqf_L96`) was **eliminated from `CAL Winkler h=1` MCS (`0/5` seeds, `p_med=0.015`)** despite entering `RAW Winkler h=1` MCS (`5/5` seeds). Five root causes were identified:
1. **Step-0 task-gradient deadlock + unconstrained `fc_out.bias [150]`:** Zero-initializing `_IQFExpert.fc_out` / `HTQFResidualHead.fc_out` with an unfrozen `TimeXer` encoder forced batch-0 CRPS task gradients to exact `0.0` across `patch_proj`, `enc_pool_proj`, `exo_embed`, `experts.fc1`, and `router_out`, while `fc_out.bias` absorbed raw `Train` drift in Epoch 1.
2. **Over-parameterized 600-scalar IQF head + weak `alpha_res=0.01` + `LayerNorm(4)` distortion + raw HAR drift:** `4 × 150` unconstrained `(h, q)` outputs overfit calm regimes and collapsed on Fold 2 (`2022`: `iqf_L96` `0.031443` on `s789`), while `LayerNorm(4)` mixed `log(sigma_t) ≈ -4.2` with `log(sigma_t/sigma_train)` and `HAR / sigma_train` drifted across multi-year regimes.
3. **Missing Epoch-0 checkpointing + unaligned `val_metric`:** Starting `best_val = inf` at Epoch 1 prevented falling back to `q_anchor` (`epoch=0`) when Epoch 1 degraded `Val-1` (locking Fold 3 at `0.020448` vs anchor `0.020392`), while unscaled `val1_crps` (~118 bars) mismatched `ScaleNormalizedTrapezoidalCRPSLoss`.
4. **Anonymous shared variate projections & minor data-hygiene gaps:** `_TiDEMarketExogenousEncoder` and `iTransformerQR` shared temporal weights without variate-ID embeddings; `downside_semivar_20d` mixed $\sigma^2$ (`~1e-4`) with $\sigma$ channels; `RobustExoScaler.fit` included untradable `0.0` filler rows; `SynchronizedPanelDataset` left `tradable=True` on missing future `close_panel` bars; `run_stage1_matrix.py` reused runs from mismatched `git_sha`s.
5. **Broken `score_scale_mode="sigma"` plumbing & flat outer-tail CQR shifts:** `FoldPredictions` lacked `sigma_cal` (`scale_cal` was never passed, silently falling back to `"spread"`), while unscaled additive CQR from volatile `Val-2` over-widened `h=1` intervals (`coverage 0.876 -> 0.911`) and shifted all 6 deep tail quantiles (`0.005..0.05`) by flat `eta_left(0.05)`.

## Decision
Implemented four disjoint DAG tasks across two waves on `feat/phase2-timexer`:

1. **Offline CQR+ACI `sigma`-Scaling Fix, Tail-Safe Calibration & Zero-GPU Audit CLI (`t1-cqr-sigma-oos-and-audit-script`, `src/evaluation/asymmetric_cqr_aci.py`, `src/evaluation/oos_pipeline.py`, `scripts/run_stage1_oos_eval.py`, `scripts/audit_cqr_modes.py`):**
   - Added `sigma_cal` and 1D/2D/3D `[T, N, H]` shape support to `FoldPredictions`, wired both `scale_cal` and `scale_test` into `stitch_calibrated_oos_folds` (eliminating silent `"spread"` fallback and exposing `effective_score_scale_mode` / `sigma_cal_present`), and reduced 2D/3D `sigma_test` cleanly to 1D for GW instruments.
   - Added `TailShiftMode` (`"flat"`, `"proportional"`, `"endpoint_only"`) to `calibrate_panel_asymmetric_cqr_aci` & `calibrate_panel_static_split_cqr`.
   - Added on-the-fly `.npz` 3D `anchor_gjr_sigma` reconstruction to `run_stage1_oos_eval.py` and built zero-GPU `scripts/audit_cqr_modes.py` sweeping `{none, spread, sigma} × gamma∈{0.0, 0.005, 0.01} × tail_mode`.

2. **Data Hygiene & Stationary 16D HAR Log-Ratios (`t2-data-hygiene-and-stationary-har`, `src/data/selective_norm.py`, `src/data/panel_dataset.py`):**
   - Added `sqrt_semivar=True` (`downside_semivar*` $\sigma^2 \to \sigma$ without cache rebuilds) and `is_tradable` masking to `RobustExoScaler.fit`.
   - Added scale-free, strictly causal `compute_stationary_har_features_panel` (`[T, N, 16]`, `har_mode="stationary_log_ratio"`) and masked `tradable[k] = False` whenever `p0` or future `p_fut` is non-finite or `<= 0`.

3. **Unblocked Step-0 Gradients, `LowRankResidualMoEHead` & Variate IDs (`t3-lowrank-head-unblock-grads-and-variate-id`, `src/models/timexer_qr.py`, `src/models/baselines_neural.py`):**
   - Added learnable `variate_id_emb` + `pool_scale_emb` to `_TiDEMarketExogenousEncoder`, `use_variate_emb` to `iTransformerQR`, and `per_horizon_channel_agg` to `DLinearQR`/`PatchTSTQR`.
   - Implemented `LowRankResidualMoEHead` (`head_type="lowrank_resmoe"`): `r_h=3` smooth horizon basis `[const, linear, exp_decay]` × `4` modes (`delta_med`, `delta_body`, `delta_left`, `delta_right` = `12` outputs/expert vs `150`), `fc_out(..., bias=False)` with `orthogonal_(gain=1e-3)` init (strictly non-zero step-0 CRPS task gradients across all backbone/expert/router params and `0.0` unconstrained bias), elementwise `router_scale_reg`/`router_scale_har` without `LayerNorm(4)` distortion, strong shrinkage (`alpha_res=0.25`, `beta_smooth=0.05`, `lambda_lb=0.05`), and `get_head_diagnostics()`.

4. **Epoch-0 Checkpointing, `crps_norm` Val Metric, `sigma_panel` Export, Telemetry & SHA Guard (`t4-epoch0-ckpt-telemetry-sha-guard-and-wiring`):**
   - Added Epoch-0 `Val-1` evaluation + `best.pt` checkpointing before Epoch 1, `crps_norm` validation metric, 3D `sigma_panel [T, N, H]` export in both `train.py` and `econometric_runner.py`, and full telemetry (`best_epoch`, `epochs_trained`, `epoch_0_val1_crps*`, `grad_norm_backbone_step0`, head diagnostics, Time-MMD weights) in `summary.json`.
   - Enforced `git_sha` purity by default in `scripts/run_stage1_matrix.py` (`--allow-mixed-sha` override), surfaced `git_shas` / `MIXED` warnings in `scripts/compare_runs.py`, enabled `use_variate_emb: true` in `itransformer_qr.yaml`, and registered `timexer_m1_lowrank_L60`, `timexer_m1_lowrank_L96`, `timexer_m1_lowrank_L60_no_har`.

## Grounding
- Paper(s):
  - `[models/architecture_audit/Ye_2026_RG_ResMoE_Cross_Sectional_Volatility.pdf | pp. 3-6 | Eqs. (3)-(7)]` (residual expert shrinkage & gate-only regime routing)
  - `[models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | pp. 8, 10 | Eqs. (7)-(13)]` (parsimonious location-scale-asymmetry quantile dynamics)
  - `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | p. 4 | Eq. (4)]` (non-crossing positive quantile increments)
  - `[models/TSmodels/SOTA/Moirai_2024.pdf | p. 4 | Sec. 3.1.2]` & `[models/TSmodels/SOTA/iTransformer_2024.pdf | pp. 3-6]` (variate identity disambiguation)
  - `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | p. 4 | Sec. 2.2]` & `[models/TSmodels/Zaffran_2022_Adaptive_Conformal_TS.pdf | pp. 3-5]` (volatility-normalized conformity scores & adaptive step size)

## Rejected Alternatives
- **Keeping exact zero-init `fc_out.weight = 0` with an unfrozen backbone:** Rejected because calculus forces $\partial \mathcal{L}_{\text{CRPS}} / \partial h_{\text{enc}} \equiv 0$ and $\partial \mathcal{L}_{\text{CRPS}} / \partial \pi_k \equiv 0$ on batch 0; orthogonal `gain=1e-3` with `bias=False` + Epoch-0 checkpointing preserves the exact GJR anchor fallback while unlocking immediate step-0 task gradients.
- **Unscaled `score_scale_mode="none"` with flat deep-tail shifts:** Rejected for heteroskedastic anchors because volatile `Val-2` shifts over-widen calm `Test` `h=1` intervals and distort `[0.005..0.035]` CRPS/wQL.

## Verification Results
- `ruff`: `uv run ruff check` across all 20 Sprint 4.10 modified/created files -> `All checks passed!`
- `mypy`: `uv run mypy --ignore-missing-imports` across all 12 Sprint 4.10 modified/created source/script files -> `Success: no issues found in 12 source files`
- `full-pytest`: `uv run pytest -q --tb=short` -> `365 passed, 72 warnings in 140.29s`
- `capped-cli-smoke`: `timexer_qr_lowrank` (`L=60, P=10, S=5`, `172,143` params, `max_train_windows=64`) -> `status=ok`, `nan_detected=False`, `best_epoch=0.0`, `grad_norm_backbone_step0=0.00647 > 0`, `fc_out_bias_norm=0.0`, `cal_crps=0.01913`, `cal_fz0=-2.6096`, `cal_fz0_clipped_rate=0.0`

## Consequences
- Stage 1 (`feat/phase2-timexer`) proceeds to **Phase 0 (zero-GPU `scripts/audit_cqr_modes.py` verification)** followed by **Phase 1 (1-seed `seed=42` Fast Gate on a single clean `HEAD` SHA)** with strict per-fold CRPS/wQL and `CAL Winkler` MCS Go/No-Go criteria before any 5-seed matrix run.
