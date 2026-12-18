# ADR-022: Level 3 Pre-GPU Ablation Hooks, Declarative Validation Matrix, and Multi-Pod SSH Sync

- **Date:** 2026-12-18
- **Status:** Accepted
- **Sprint:** Sprint L3-Prep (`exp/level3-validation`)

## Context
Following `v1.1-stage1-framework` (`ADR-019`–`ADR-021`), three pre-GPU code hooks were required before executing the Level 3 remote validation matrix on Runpod:
1. **Standard-RevIN single-factor ablation (`W2.1`):** By default, `Stage1Forecaster` and all clean backbones enforce Selective RevIN (`norm_scope in ("none", "target_only")`) so exogenous volatility and macro level signals (`Parkinson`, `Garman-Klass`, `VIX`, downside semivariance) are never erased by per-window instance normalization. Quantifying the causal contribution of Selective RevIN requires an explicit opt-in `norm_scope="all"` ablation that window-normalizes all `0..C-1` channels—including the non-target channels consumed by `Stage1Forecaster` (`compute_causal_revin_regime_stats` and `NeuralHorizonScaleHead`) when `PatchTST` operates under `channel_readout="target_only"`—without weakening the default safety guard.
2. **2×3 Aggregator × Intra-Bag Deduplication Factorial (`W2.3 / H4`):** Causal intra-bag cosine syndication deduplication (`dedup_intra_bag_cos_threshold`, `dedup_duplicate_weight`) previously existed only inside `SetTransformerTextEncoder`, preventing an unconfounded factorial separation of deduplication from set self-attention across `NaiveMeanTextEncoder` and `GatedAttentionMILTextEncoder`.
3. **Declarative Validation Matrix & Multi-Pod SSH Alias Support:** Level 3 requires a single declarative YAML matrix (`configs/matrices/level3_validation.yaml`) covering all `144` neural GPU fold-jobs across 5 groups plus `18` equal-information CPU baseline fold-jobs, alongside `--alias` support in `scripts/pod_sync_ssh.py` for multi-pod SSH endpoint management.

## Decision
1. **Opt-In Standard-RevIN Switch (`src/stage1/contracts.py`, `src/stage1/forecaster.py`, `src/models/backbones/`, `src/training/builder.py`, `configs/backbone/*.yaml`):**
   - Preserved `allow_unsafe_norm_scope: bool = False` as the strict default across `validate_stage1_norm_scope`, `validate_backbone_norm_scope`, `selective_target_instance_norm`, and all five backbones (`ValueError` raised whenever `norm_scope="all"` is requested without opt-in).
   - Under `allow_unsafe_norm_scope=True, norm_scope="all"`, `selective_target_instance_norm` applies detached per-window normalization `((x_stat - mu) / sqrt(var + eps))` across all `0..C-1` channels along `dim=1` (matching `target_only` channel-0 variance-epsilon arithmetic to `< 1e-6`), and `Stage1Forecaster.forward` propagates window-normalized `(x_endo_head, x_exo_head)` and recomputed `regime_stats` to `quantile_head` and `scale_head` without double-normalizing channel 0 inside the backbone while retaining `revin_sigma` as the output inverse-denormalization `base_scale` anchor.
2. **Shared Causal Intra-Bag Cosine Deduplication (`src/models/text_mil.py`, `configs/aggregator/{naive_mean,gated_mil}.yaml`):**
   - Extracted `_compute_intra_bag_dedup_mask(mixed, bag_mask_bool, has_news, cos_threshold=...)` computing causal lower-triangular (`tril(diagonal=-1)`) float32 L2-normalized cosine duplicate masks over active article slots (`zero-op` `(None, 0.0)` when `cos_threshold <= 0.0` or `M <= 1`).
   - Wired `dedup_intra_bag_cos_threshold: float = 0.0`, `dedup_duplicate_weight: float = 0.1`, and `"text_syndication_dup_rate"` telemetry into `NaiveMeanTextEncoder` (multiplicative slot down-weighting before masked mean normalization), `GatedAttentionMILTextEncoder` (`log(dedup_duplicate_weight)` pre-softmax logit bias), and `SetTransformerTextEncoder` (bit-exact parity).
3. **Declarative Level 3 Matrix & Multi-Pod SSH Alias (`configs/matrices/level3_validation.yaml`, `scripts/pod_sync_ssh.py`, `tests/test_16_level3_prep_gate.py`):**
   - Authored `configs/matrices/level3_validation.yaml` expanding to `144` GPU jobs (`group_a_patchtst_late=15`, `group_b_core_ablations=36`, `group_c_agg_dedup_factorial=45`, `group_d_dlinear_parity=30`, `group_e_c100_scaling=18`) and `18` CPU baseline jobs (`group_cpu_baselines=18` with `--lookback 60 --gamma 0.0`).
   - Added regex-validated `--alias` (default `runpod-active`) and `--config-dir` flags to `scripts/pod_sync_ssh.py` (`chmod 0755`, atomic `0600` config write, zero secret exposure) and verified all contracts in `tests/test_16_level3_prep_gate.py`.
4. **GPU-Resident `IndexedTextBagStore` & CUDA `bfloat16` Autocast (`src/data/indexed_text_bags.py`, `src/training/engine.py`, `src/training/evaluator.py`, `src/stage1/fusions.py`, `configs/train/default.yaml`):**
   - Added `IndexedTextBagStore.to(device)` (retaining compact `float16` `slot_embs`) and `maybe_stage_text_store_on_device` staging the store once before training on CUDA when `store.nbytes <= 4_000_000_000` (4 GB cap), executing `encode_windows` (`win_dates`, `torch.unique`, `slot_grid`, `act_slots`, `slot_embs[act_slots]`) directly on GPU with zero CPU gather or host-to-device slot copies (`max_abs_diff == 0.0` parity vs host gather).
   - Added `train.amp_bf16: true` (strictly active only when `device.type == "cuda"` and `torch.cuda.is_bf16_supported()`, zero-op on CPU), wrapping `forward_stage1_batch` in `torch.amp.autocast("cuda", dtype=torch.bfloat16)` while evaluating `criterion`, `aux_fn`, `apply_excess_loss_ogm_ge`, and exported prediction bundles in FP32.

## Grounding
- Paper(s):
  - `[models/TSmodels/PatchTST.pdf | p. 3 | Sec. 3.1]` (per-window instance normalization / RevIN)
  - `[models/TSmodels/TimeXer.pdf | pp. 4-5 | Sec. 3.1]` (endogenous target vs exogenous variate handling)
  - `[models/Ilse2018_AttentionDeepMIL.pdf | pp. 2-3 | Eqs. (7)-(9)]` (Gated Attention MIL pooling)
  - `[models/Lee2019_SetTransformer.pdf | pp. 3-4 | Eqs. (6)-(9)]` (Set Transformer SAB/PMA pooling)
  - `[models/Time-MMD.pdf | pp. 4-5 | Sec. 3.2]` & `[models/TSmodels/Linear.pdf | pp. 3-4 | Sec. 3.2]`
- Canonical Modules: `src/models/backbones/norm.py`, `src/stage1/forecaster.py`, `src/models/text_mil.py`, `configs/matrices/level3_validation.yaml`, `scripts/pod_sync_ssh.py`, `tests/test_16_level3_prep_gate.py`

## Rejected Alternatives
- **Permitting `norm_scope="all"` globally without `allow_unsafe_norm_scope=True`:** Rejected because accidental YAML overrides could silently destroy exogenous volatility level signals in production Stage 1/2 runs and violate Selective-RevIN safety invariants.
- **Implementing `patchtst_msgca_std_revin` only inside `PatchTSTBackbone._encode_patch_channels`:** Rejected during Mode C audit because `PatchTST` defaults to `channel_readout="target_only"`, which slices channel `0` immediately and would have left `NeuralHorizonScaleHead` consuming unnormalized `x_endo[:, :, 1:]` and `x_exo` (turning the ablation into a dead-channel no-op).

## Verification Results
- `ruff`: `uv run ruff check src/ tests/ scripts/pod_sync_ssh.py` -> `0` errors (`uv run ruff check .` -> `0` errors)
- `mypy`: `uv run mypy src/ tests/` -> `0` errors across `67` source files
- `pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -q --tb=short` -> `90 passed` (`100%` pass including 35-combo `< 1e-6` golden parity, GPU-resident `IndexedTextBagStore` parity, `amp_bf16` CPU no-op/FP32 loss casts, and `test_16_level3_prep_gate.py`)
- `matrix dry-run`: `scripts/run_stage1_matrix.py --matrix configs/matrices/level3_validation.yaml --dry-run` -> `162` total jobs (`144` GPU + `18` CPU)
- `LOC budget`: `src/ = 10,352 <= 10,500` LOC; total tracked code/configs `= 17,845 <= 18,000` LOC

## Consequences
- Branch `exp/level3-validation` is ready for remote Runpod execution via `/experiment-orchestrator` (`144` GPU fold-jobs + `18` CPU baseline fold-jobs) with deterministic resume, fold `.pt` bundle export (`val2_predictions.pt`, `test_predictions.pt`), and multi-pod SSH alias isolation.
