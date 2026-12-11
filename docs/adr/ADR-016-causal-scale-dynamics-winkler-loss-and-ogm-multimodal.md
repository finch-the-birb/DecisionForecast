# ADR-016: Causal Full-History Scale Dynamics (`ewma_full` / `pdv_asym`), Asymmetric HAR+VIX Scale Head, Horizon-Adaptive ReZero `DirectIQFHead`, `CRPS + Winkler` Loss, Balanced `OGM-GE` Multimodal Fusion, and `vol_macro` Variate Selection

- **Date:** 2026-12-08
- **Status:** Accepted
- **Sprint:** Sprint 4.15 (`docs/specs/SPEC-SPRINT-4.15-SCALE-DYNAMICS-AND-MULTIMODAL-REMEDIATION.md`)

## Context
Empirical audit of Sprint 4.14 (`fe81a26`, `c100` $N=100$ & `c300` $N=300$, `endpoint_only`, `gamma=0.0`) confirmed `0.0` quantile crossings, `0.997–1.000` `left_z2_pass_rate`, and raw-CRPS parity/victory of `DLinear L=60` and `PatchTST L=60` over `gjr_garch_frozen`, while pinpointing 6 remaining implementation bottlenecks:
1. **Truncated-window EWMA restart (`src/data/selective_norm.py`):** Restarting `ewma_var = ret[0]^2` inside window `L` placed `(1 - 2/21)^19 = 14.9%` variance weight on a single return at `L=20` and recomputed RevIN twice per sample in Python loops.
2. **Off-by-one VIX index & symmetric 4D scale features (`src/models/direct_quantile_heads.py`):** `vix_exo_idx=15` indexed `spy_rv_20d` instead of `vix_log_level` (`idx=16`), omitting intraday range (`parkinson_vol`, `gk_vol`), downside leverage shocks, HAR ratios, VIX jump/term-structure (`idx 17, 18`), `h_enc`, and news volatility features.
3. **Over-conservative `qwcrps_es` (`lambda_left=3.0` + `fz_sigmoid`) & static `df=5.0`:** Pure `crps_norm` beat `qwcrps_es` across all Gate A metrics while `PatchTST`/`DLinear` missed `12/12` CAL MCS solely on `h1/h5/h10_winkler`, and constant `student_t_df=5.0` over-widened `h=10` intervals.
4. **`1000x` backbone gradient bottleneck & asymmetric grad-norm telemetry:** `DirectIQFHead.out_proj.weight ~ N(0, 1e-3)` shrank Step-0 backbone gradients (`0.0008`), causing `best_epoch=1` early stopping on Fold 3, while `_compute_backbone_grad_norm` excluded `direct_head` only for `TimeXerQR`.
5. **Multimodal gradient starvation:** Exact `0.0` gate initialization choked Step-0 gradients into `SetTransformer`/`GatedMIL`, and news shocks never entered `NeuralHorizonScaleHead`.
6. **`iTransformer L=60` variate overfitting:** Projecting all `22` channels degraded `iTransformer` from `L=20` (`0.02437`) to `L=60` (`0.02450`).

## Decision
Implemented four file-isolated Neon worker tasks across two parallel waves on `feat/phase2-timexer`:

1. **Causal Full-History Scale, `asym_har_v2` Scale Head & ReZero Horizon-Adaptive `DirectIQFHead` (`t1-scale-and-direct-head`, `51bb725`):**
   - Exported `EXO_COLUMNS` (`19` ch), `EXO_IDX_*` (`EXO_IDX_VIX_LOG_LEVEL = 16`), and `EXO_VOL_MACRO_INDICES` (`11` ch) in `src/features/orthogonal_basis.py`.
   - Added GARCH-MLE-free `compute_causal_prefix_vol_panel` (`mode ∈ {"ewma_full", "pdv_asym"}` with $w_0=0.70, w_-=0.60$ and non-tradable variance carry-forward) in `src/data/selective_norm.py`, precomputed once in `SynchronizedPanelDataset.__init__` for $O(1)$ causal lookup.
   - Fixed `NeuralHorizonScaleHead.vix_exo_idx = 16`, added `scale_feature_mode="asym_har_v2"` (12D conditional volatility vector: level, trend, `pos_shock`, `neg_shock`, Parkinson/GK ratios, 5d/22d HAR ratios, downside exo vol, and VIX level/delta/term) plus ReZero-gated `h_enc` (`alpha_enc=0.05`) and empty-news-masked `news_scale_feats [B, 4]` (`alpha_news=0.05`) with zero-init `out_proj` (exact Step-0 $\sqrt{h}\,\sigma_t$ parity).
   - Upgraded `DirectIQFHead` with horizon-adaptive $\nu(h) = \nu_1 + (\nu_H - \nu_1)\frac{\sqrt{h}-1}{\sqrt{H}-1}$ (`student_t_df_end=12.0`) and Xavier `out_proj` + learnable ReZero scalar `residual_scale` (`0.1`), increasing Step-0 backbone gradient norm by `>=10x`.

2. **Calibrated `CRPS + Centered Winkler` Loss (`t2-crps-winkler-loss`, `f163e90`):**
   - Implemented `ScaleNormalizedCRPSWinklerLoss` (`loss.kind="crps_winkler"`) in `src/models/quantile_losses.py`: $\mathcal{L}_{\text{CRPS-norm}} + \lambda_{\text{winkler}} S_{0.10}(\hat q_{0.05}, \hat q_{0.95}; y)/\hat\sigma + \lambda_{\text{sym\_tail}} \mathcal{L}_{\text{qwCRPS}}(v_2)$ where $v_2(\tau) = (2\tau-1)^2$, verified by Monte Carlo properness checks and `bf16`/NaN-mask safety.

3. **Balanced Multimodal Learning (`OGM-GE` + Aux Text Loss + News-to-Scale) & Symmetric Telemetry (`t3-multimodal-ogm-and-train`, `a45a386`):**
   - Added `compute_causal_news_scale_feats`, detached-scale unimodal branch prediction caching (`get_latest_branch_predictions`), warm gate support (`0.05` in Sprint 4.15 configs while preserving `win_has_news==0` bit-exact unimodal parity), masked auxiliary text CRPS supervision (`lambda_text_aux=0.15`), OGM-GE TS-backbone encoder gradient modulation (`ogm_alpha=0.5` when $\rho_t^{\text{ts}} > 1$), `val_metric=loss_total`, and symmetric `_compute_backbone_grad_norm` + `grad_norm_text_step0` + `grad_norm_direct_head_step0` across all 4 backbones.

4. **Compact `vol_macro` Variate Selection, Gating & Gate A/B Matrix Groups (`t4-backbones-configs-and-matrix`, `7ac3803`):**
   - Threaded all Sprint 4.15 head/scale args across `DLinearQR`, `PatchTSTQR`, `iTransformerQR`, and `TimeXerQR`, added `exo_subset="vol_macro"` (slicing 11 encoder exo channels while preserving full 19-ch `x_exo` for `NeuralHorizonScaleHead`), inverted non-target `variate_dropout`, and TFT-style `use_var_gate`.
   - Added `fnspid_stage1_{,clean300_}ewma_full.yaml`, 12 `*_s415_{direct,timemmd,msgca}.yaml` model configs, and 28 Gate A/B specs (`lr=3e-4, head_lr_mult=1.0, patience=7, epochs=25`) with `--group {s415_gateA_c100, s415_gateA_c300, s415_gateB_c100, s415_gateB_c300}` in `scripts/run_stage1_matrix.py`.

## Grounding
- `[models/probabilistic_finance/Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)]` & `[models/architecture_audit/Liu_Luger_2026_Quantile_Scale_Dynamics_VaR_ES.pdf | pp. 9-10 | Eqs. (12)-(13)]`: Causal path-dependent asymmetric scale dynamics.
- `[models/multimodal/Rahimikia_2024_Realised_Volatility_Word_Embedding.pdf | pp. 1, 6 | Sec. 1-2]`: HAR + news volatility forecast complementarity.
- `[models/TSmodels/Chung_2021_Beyond_Pinball_Loss.pdf | p. 7 | Sec. 3.3]` & `[models/probabilistic_finance/Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | p. 5 | Eq. (8), Table 2]`: Proper centered Interval/Winkler score and symmetric two-tail $v_2(\tau)=(2\tau-1)^2$ qwCRPS.
- `[models/TSmodels/Bachlechner_2021_ReZero.pdf | p. 3 | Eq. (4)]`: ReZero residual scalar gating preserving $O(1)$ Jacobian conditioning.
- `[models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]`: On-the-fly Gradient Modulation (`OGM-GE`).
- `[models/TSmodels/TFT_2021.pdf | pp. 7-8 | Eqs. (6)-(8)]`: Gated exogenous variable selection.

## Verification Results
- `ruff` (all Sprint 4.15 touched/created `.py` files & configs): `All checks passed!` (`0` errors)
- `mypy --ignore-missing-imports` (all 10 Sprint 4.15 `src/` & `scripts/` files): `Success: no issues found in 10 source files`
- `cross-wave-audit`: `56/56` jobs across `s415_gateA_c100`, `s415_gateA_c300`, `s415_gateB_c100`, `s415_gateB_c300` compose, build, forward/backward with `0%` crossings and finite non-zero gradients.
- `smoke-pytest`: `418 passed, 74 deselected in 126.92s` (`+37` new Sprint 4.15 smoke tests, `0` failures); `forbidden-diff`: `0` lines changed on protected files.
