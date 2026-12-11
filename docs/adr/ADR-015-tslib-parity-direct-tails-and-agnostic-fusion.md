# ADR-015: TSLib Architecture Parity, Tail-Robust Direct Quantile Heads (`DirectIQF` / `DirectHTQF` + `qwCRPS-ES`), Model-Agnostic Multimodal Fusion (`Time-MMD` & `MSGCA`), Set Transformer Text Aggregation, and `N=300` Equity Scaling

- **Date:** 2026-12-08
- **Status:** Accepted
- **Sprint:** Sprint 4.14 (`docs/specs/SPEC-SPRINT-4.14-TSLIB-PARITY-DIRECT-TIMEMMD.md`)

## Context
Honest `endpoint_only` OOS evaluation in Sprint 4.13 (`stage1_oos_s413_gate_s42_ep_g0`) exposed three structural bottlenecks:
1. **Unequal baseline harness & custom TimeXer deviations from `thuml/Time-Series-Library` (`TSLib`):** Legacy `PatchTSTQR` and `iTransformerQR` defaulted to `use_instance_norm: false`, `L=96`, `quantile_huber`, and no `HorizonScaleHead`; `PatchTSTQR` raised `ValueError` on arbitrary stride instead of TSLib `ReplicationPad1d((0, stride))`; `DLinearQR` lacked `kernel_size <= seq_len` odd clamping and target-only readout; and `TimeXerQR` bundled custom `TiDE+MASTER` exo gating and a TimeXer-only `M3` text cross-attention layer.
2. **Pure-direct left-tail under-dispersion without GJR-GARCH quantile anchoring:** Unanchored linear direct heads (`timexer_m1_1_scalehead_L20`) under-covered left crashes (`raw_coverage=0.8492`, `raw_left_tail_rate=0.0814`, `L_Z2_mean=-0.3139`, `3/12` MCS) because Gaussian-symmetric linear logits under equal-weight `crps_norm` ignore kurtosis and Expected Shortfall ($\text{ES}_{0.05}$).
3. **Broken multimodal late fusion & single-instance MIL scoring:** Legacy `TimeMMDLateFusionWrapper` pooled zero-padded non-news days (~70% of window steps), initialized `weight_text=0.2` (perturbing calibrated numeric predictions at Step 0), and discarded monotonic head structure, while `GatedAttentionMILTextEncoder` (`T2`) scored articles independently without intra-bag syndication deduplication.

## Decision
Implemented four file-isolated DAG tasks across three waves on `feat/phase2-timexer`:

1. **Strict TSLib Backbone Parity & Pure Direct Quantile/Scale Heads (`t1-tslib-clean-and-direct-heads`, `src/models/direct_quantile_heads.py`, `src/models/baselines_neural.py`, `src/models/timexer_qr.py`):**
   - Aligned all 4 backbones with `TSLib` and exposed a unified 4-backbone fusion protocol (`encode_tokens`, `pool_tokens_to_repr`, `encode_repr`, `project_repr_to_standardized_quantiles`, `denormalize_standardized`): `DLinearQR` (`eff_kernel` odd clamp, `target_only_readout`), `PatchTSTQR` (`ReplicationPad1d((0, patch_stride))`, `channel_readout="target_only"`, `head_dropout`, `norm_scope`), `iTransformerQR` (`use_instance_norm=True`, `norm_scope`), and `TimeXerQR` (`endo_target_only_to_exo=True` routing target return to `patch_proj` and auxiliary `parkinson`/`log_vol` to `exo_embed`, disabling custom `tide_gate`/`destat`/`har`/`M3` in `timexer_tslib_*`).
   - Added GJR-free `DirectIQFHead` (median-centered cumulative `softplus` increments initialized to unit-variance Student-$t_5$ knot spacing; 0% crossings in `train()` and `eval()`), `DirectHTQFHead` (4-parameter heavy-tailed quantile function, Yan et al. 2018 Eq. 6), and `NeuralHorizonScaleHead` (`scale_source="revin_neural"` atop causal `revin_sigma` + 4D window regime stats, zero-init `out_proj` for exact Step-0 $\sqrt{h}\,\sigma_{t,\text{RevIN}}$ parity).

2. **Tail-Robust Direct Quantile + Joint VaR/ES Loss (`t2-tail-robust-direct-loss`, `src/models/quantile_losses.py`):**
   - Implemented `TailRobustDirectQuantileLoss` (`loss.kind="qwcrps_es"`): combines Gneiting–Ranjan (2011) left-tail-weighted scale-normalized Huber CRPS ($v(\tau) = 1 + \lambda_{\text{left}}(1-\tau)^{p_{\text{left}}}$) with analytical trapezoidal $\widehat{\text{ES}}_{\alpha}$ (`alpha_es=0.05` over $\{0.01, 0.025, 0.05\}$) and strictly consistent joint `(VaR, ES)` scoring (`es_kind ∈ {fz_sigmoid, huber_es, fz0, none}`), masked-NaN and `bf16`/`fp32`/`fp64` safe.

3. **Set Transformer Text Aggregation (`T3`) & Model-Agnostic Multimodal Wrappers (`t3-multimodal-fusion-and-set-tx`, `src/models/text_mil.py`, `src/models/multimodal_fusion.py`, `src/training/train.py`):**
   - Added `SetTransformerTextEncoder` (`T3`: `FinBERTLayerMixer` -> optional causal lower-triangular intra-bag cosine syndication discount -> masked `SAB` -> multi-seed `PMA_k` with Hawkes decay bias -> post-PMA `SAB`, empty-bag/`M=0` NaN-safe).
   - Built model-agnostic `TimeMMDLateFusionWrapper` (`weight_num=1.0`, `weight_text=0.0` residual init, `day_has_news` & `win_has_news` zero-masking, pre-reconstruction raw-logit/raw-param fusion for `DirectIQFHead`/`DirectHTQFHead`) and `MSGCACrossModalFusionWrapper` (primary numeric tokens query masked daily text tokens via cross-attention + `sigmoid(H_i W_b + b_b)` gating + zero-init `tanh(msgca_gate)` residual), guaranteeing Step-0 and empty-news bit-exact unimodal parity across all 4 backbones.

4. **Unified TSLib Configs, `paper_clean_300` (`N=300`) Scaling & 31 Gate A/B Matrix Specs (`t4-configs-universe-and-tests`, `configs/`, `scripts/`, `tests/`):**
   - Fixed `use_instance_norm: true` in `patchtst_qr.yaml` and `itransformer_qr.yaml`; added `{dlinear,patchtst,itransformer,timexer}_tslib_{direct,timemmd,msgca}.yaml`, `itransformer_qr_timemmd.yaml`, and `configs/data/fnspid_stage1_clean300.yaml` (`clean_universe_size: 300`, `revin_vol_mode: ewma`, `use_frozen_gjr_anchor: false`).
   - Wired `paper_clean_300` across `prepare_stage1_cache.py`, `run_stage1_econometric.py`, `run_stage1_matrix.py`, and `train.py`, registered `31` Gate A & Gate B specs (`79` ablations total, `endpoint_only`, `gamma=0.0`), and added `tests/test_sprint414_tslib_direct_fusion_smoke.py`.

## Grounding
- `[models/TSmodels/DLinear.pdf]`, `[models/TSmodels/PatchTST.pdf]`, `[models/TSmodels/iTransformer.pdf]`, `[models/TSmodels/TimeXer.pdf | pp. 4-6 | Eqs. (2)-(8)]` & `thuml/Time-Series-Library` (`DLinear.py`, `PatchTST.py`, `iTransformer.py`, `TimeXer.py`).
- `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]` & `[models/probabilistic_finance/Yan_2018_Parsimonious_Quantile_Tail_Dynamics.pdf | p. 4 | Eq. (6)]`: Non-crossing IQF and 4-parameter HTQF heads.
- `[models/probabilistic_finance/Gneiting_Ranjan_2011_Quantile_Weighted_CRPS.pdf | p. 5 | Eq. (8)]`, `[models/probabilistic_finance/Dimitriadis_Bayer_2019_Joint_VaR_ES.pdf | pp. 4-5, 8 | Eq. (2.2)]`, `[models/probabilistic_finance/Yu_2025_Deep_Neural_ES_Tail_Robustness.pdf | pp. 3, 9, 17]`: Proper quantile-weighted CRPS and joint `(VaR, ES)` losses.
- `[models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]`, `[models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]`, `[models/multimodal/Lee_2019_Set_Transformer.pdf | pp. 3-4 | Eqs. (6)-(12)]`: Model-agnostic `Time-MMD` / `MSGCA` fusion and Set Transformer `SAB + PMA_k` aggregation.

## Verification Results
- `ruff` (all 14 Sprint 4.14 touched/created `.py` files & configs): `All checks passed!` (`0` errors)
- `mypy` (all 10 Sprint 4.14 `src/` & `scripts/` files): `Success: no issues found in 10 source files`
- `smoke-pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 120 uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> **`381 passed, 74 deselected in 113.06s`** (`0` failures)
- `full-pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -o "markers=smoke" -q --tb=short` -> **`455 passed in 126.54s`** (`0` failures)
- `forbidden-diff`: `git diff 00b8ec2..ed583f9 -- configs/model/timexer_qr.yaml configs/model/patchtst_qr_timemmd.yaml pyproject.toml uv.lock` -> empty.
