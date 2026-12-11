# ADR-017: Selective RevIN Exogenous Integrity, Compact Transformer Pooling, Prior-Anchored Excess-Loss `OGM-GE`, and TSLib-Grounded `TimeMixerQR`

- **Date:** 2026-12-09
- **Status:** Accepted
- **Sprint:** Sprint 4.16 (`docs/specs/SPEC-SPRINT-4.16-EXOGENOUS-NORM-MULTIMODAL-AND-TIMEMIXER.md`)

## Context
Empirical audit of Sprint 4.15.1 (`c199654`, `c100` $N=100$ & `c300` $N=300$, `endpoint_only`, `gamma=0.0`) confirmed `DLinear` (`L=20/60`) and `PatchTST` beat `gjr_garch_frozen` across all horizons with `12/12` `CAL MCS`, while identifying four architectural/optimization bottlenecks:
1. **Selective RevIN violation on exogenous variates:** `_channel_instance_norm(..., norm_scope="non_target_only")` in `iTransformerQR` and `use_exo_instance_norm=True` in `TimeXerQR` erased absolute regime levels on pre-scaled `x_exo` (`VIX`, `RSI`, calendar `sin/cos`, `HAR` vol), causing Fold 2 (`2022`) bear-market collapse (`0.03152` vs `0.02985`), while `endo_target_only_to_exo=True` blinded `TimeXer` global attention to Parkinson/GK range volatility.
2. **Transformer representation bloat & `C100`/`C300` batch-size confound:** Flattening `n_patches * d_model = 448` (`PatchTST`/`TimeXer` at `L=60`) starved Step-0 backbone gradients (`0.008–0.017` vs `0.40`), `TimeXer` skipped TSLib right-boundary `ReplicationPad1d`, unregularized `MSGCA` (`43k` params) overfit `C100`, and `batch_size=32` vs `16` halved gradient updates on `C300`.
3. **Near-inactive `OGM-GE` ratio & missing recency telemetry:** Raw CRPS ratio $\rho = \mathcal{L}_{\text{txt}}/\mathcal{L}_{\text{ts}} \approx 1.015$ around the Student-$t$ null prior $\mathcal{L}_0 \approx 0.585$ kept $k_{\text{ts}} \approx 0.993$, and `_compute_text_grad_norm` omitted `recency_decay_raw`.
4. **Missing multi-scale MLP baseline (`TimeMixer`):** Stage 1 lacked a channel-independent multi-scale decomposable MLP backbone (`TimeMixer`, ICLR 2024) between `DLinear` and patched Transformers.

## Decision
Implemented four file-isolated worker tasks across two parallel waves + Mode C audit (`APPROVE`):
1. **Selective RevIN Exogenous Integrity (`t1-s416ab-revin-pooling`, `efac9f4`):** Extended `_channel_instance_norm` (`src/models/baselines_neural.py`) with `norm_scope ∈ {"target_only", "none"}`, preserving exogenous regime levels (`iTransformer` `norm_scope: none` / `target_only`; `TimeXer` `use_exo_instance_norm: false`, `endo_target_only_to_exo: false`) without touching `*_s415_*.yaml`.
2. **Compact Transformer Pooling, Regularization & Batch Parity (`t1` + `t3` + `t4`):** Added `pool_mode="mean_last"` (`d_repr = 2 * d_model = 128`) to `PatchTSTQR` & `TimeXerQR`, TSLib `use_replication_pad=True` (`ReplicationPad1d((0, S))`, `n_patches=6` at `L=60, P=12, S=12`) to `TimeXerQR`, `init_residual_scale=0.25`, `fusion_dropout=0.2`, per-group `train.text_weight_decay=0.02` on `TimeMMD`/`MSGCA` & news-scale modules, and unified `train.batch_size=16` across `C100` & `C300`.
3. **Prior-Anchored Excess-Loss `OGM-GE` & Telemetry (`t3-s416bc-train-ogm`, `77c775a`):** Normalized `compute_ogm_k_ts` against detached Student-$t$ null-prior loss $\mathcal{L}_0$ ($\rho_{\text{ex}} = \max(\mathcal{L}_0 - \mathcal{L}_{\text{ts}}, \epsilon)/\max(\mathcal{L}_0 - \mathcal{L}_{\text{txt}}, \epsilon)$, $k_{\text{ts}} = \max(k_{\min}, 1 - \tanh(\alpha\,\text{clip}(\rho_{\text{ex}}-1, 0, 2)))$ with `k_min=0.5`, logging `ogm_rho_excess_mean`, legacy fallback when `loss_null=None`), added `recency_decay_raw` to `_compute_text_grad_norm`, and dropped redundant `symtail25` specs.
4. **TSLib-Grounded `TimeMixerQR` (`t2-s416d-timemixer`, `9587279`):** Added `src/models/timemixer_qr.py` matching `thuml/Time-Series-Library/models/TimeMixer.py` (`AvgPool1d` multi-scale `{60, 30, 15}`, `PastDecomposableMixing` bottom-up seasonal + top-down trend + residual `out_cross_layer`, `channel_independence=True` default, FMM `predict_layers[m]: Linear(L_m, 1)` emitting `[B, 3, 64]` scale tokens into `DirectIQFHead` + `NeuralHorizonScaleHead(asym_har_v2)` & `TimeMMD`/`MSGCA`, omitting TSLib per-window `Normalize` to uphold Selective RevIN) + 12 `*_s416_*.yaml` configs and `s416_{gate,full}_{c100,c300}` matrix groups (`a7307b5`).

## Grounding
- Paper(s): `[models/TSmodels/TimeMixer.pdf | pp. 4-5 | Eqs. (1)-(6)]`; `[models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]`; `[models/nonstationarity/Role_of_RevIN_Berthelier_2026.pdf | pp. 4-5 | Table 1]`; `[models/TSmodels/TimeXer.pdf | pp. 4-6 | Eqs. (2)-(8)]`.
- Reference Repo(s): `https://github.com/thuml/Time-Series-Library/blob/main/models/TimeMixer.py` (`PastDecomposableMixing`, `MultiScaleSeasonMixing`, `MultiScaleTrendMixing`, `__multi_scale_process_inputs`).

## Rejected Alternatives
- **Applying TSLib's per-window `Normalize` inside `TimeMixerQR`:** Rejected because re-centering bounded/non-negative volatility and macro exogenous channels violates Selective RevIN and repeats the `iTransformer`/`TimeXer` Fold 2 crisis regression.
- **Unbounded excess-loss damping ($k_{\min}=0$):** Rejected in favor of $k_{\min}=0.5$ (`clip(rho_ex - 1, 0, 2)`) to prevent TS-backbone collapse on noisy early-epoch text batches.

## Verification Results
- `ruff`: `uv run ruff check` on all Sprint 4.16 `src/`, `scripts/`, `tests/` files -> `All checks passed!` (`0` errors).
- `mypy`: `uv run mypy --ignore-missing-imports` on all 5 Sprint 4.16 source modules -> `Success: no issues found in 5 source files`.
- `cross-wave & smoke-test`: `14/14` `S416_ALL_MODELS` compose & pass 1-batch forward/backward (`0%` crossings, finite `gn_bb` & `gn_txt`); `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 150 uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `448 passed, 74 deselected in 129.39s` (`0` forbidden-path diff lines).

## Consequences
Ready for single-seed (`seed=42`, Folds `1–3`) Sprint 4.16 validation launch (`--group s416_gate_c300` & `--group s416_gate_c100`, `18` jobs each, `batch_size=16`, `endpoint_only`, `gamma=0.0`) via `/experiment-orchestrator`.
