# ADR-019: Stage 1 Plug-In Protocols, Selective-RevIN Backbones, and 35-Combo Golden Parity

- **Date:** 2026-12-14
- **Status:** Accepted
- **Sprint:** Sprint R1 (Track 1 Work Package 1A — Phases 0 & 1)

## Context
Following Stage 1 benchmark completion (frozen at tag `v1.0-paper-stage1-pre-refactor`, `4e912e1`), the monolithic `src/` codebase (`~29.8k` LOC across `src/`, `69.1k` LOC repository-wide) duplicated quantile heads, horizon-scale heads, denormalization math, and `forward_panel` loops across `baselines_neural.py`, `timemixer_qr.py`, `timexer_qr.py`, and `multimodal_fusion.py`, while relying on `inspect.signature` probing, mutable `self._latest_*` side-channels, and hardcoded `768`-dim FinBERT coupling. Refactoring directly via destructive edits risked subtle numerical drift across the 5 retained time-series backbones, 3 multimodal fusions, and 3 text-bag aggregators prior to Level 3 statistical remediation and Stage 2 Conformal SOCP integration.

## Decision
1. **Phase 0 Deterministic Golden Reference (`src/stage1/golden_snapshot.py`):**
   - Locked a deterministic `seed=42` 5-step train-mode (`forward` + `pinball_loss` + `backward` + `AdamW`) reference trajectory over all **35 canonical combinations** (`5` backbones `{dlinear, patchtst, timemixer, timexer, itransformer}` $\times$ `3` fusions `{none, timemmd, msgca}` $\times$ `3` text aggregators `{naive_mean, gated_mil, set_transformer}`, covering all 45 grid triples) on a synthetic mixed empty/sparse/dense news batch (`B=4, L=60, H=10, Q=15, d_exo=12, M=4, raw_dim=768`), persisted locally under gitignored `artifacts/golden/stage1_golden_s42.npz` with `< 1e-7` on-demand regeneration reproducibility.
2. **Six Decoupled Plug-In Protocols & Flat Registries (`src/stage1/contracts.py`, `src/stage1/registry.py`):**
   - Defined `@runtime_checkable` `TSBackboneProtocol`, `EmbeddingProviderProtocol`, `TextBagAggregatorProtocol`, `FusionProtocol`, `QuantileHeadProtocol`, and `ScaleHeadProtocol`, paired with immutable `FusionState(h_repr, branch_aux, news_scale_feats, diagnostics)` and `Stage1Output(q_hat [..., H, Q], sigma_h [..., H], valid_mask, diagnostics)` consumed downstream by Level 3 calibration/evaluation and Stage 2 SOCP.
   - Enforced the **Selective-RevIN invariant** (`validate_stage1_norm_scope`: `norm_scope in {"none", "target_only"}` strictly; raises `ValueError` on `"all"` or `"non_target_only"` so volatility/macro exogenous channels `x_exo` are never erased by per-window temporal instance normalization).
3. **Model-Agnostic Embedding Providers & Text Aggregators (`src/data/embedding_providers.py`, `src/models/text_mil.py`):**
   - Added lazy/offline-testable `FinBERTEmbeddingProvider` (`ProsusAI/finbert`, `raw_dim=768`), `HFTransformerEmbeddingProvider` (any HuggingFace encoder, masked `mean`/`cls` pooling, optional L2 norm), `PrecomputedEmbeddingProvider` (`.npy`/`.npz`/`.parquet`/mapping), and `build_embedding_cache_metadata`.
   - Registered `naive_mean`, `gated_mil`, and `set_transformer` with `out_dim = d_out + 1`, arbitrary `raw_dim`, and 3D `[K, M, raw_dim]` slot dispatch alongside bit-exact 4D `[B, L, M, raw_dim]` support.
4. **Pure Head-Free Backbones & Side-Channel-Free `Stage1Forecaster` (`src/models/backbones/`, `src/stage1/{heads,fusions,forecaster,legacy_bridge}.py`):**
   - Extracted pure head-free `DLinearBackbone`, `PatchTSTBackbone`, `iTransformerBackbone`, `TimeMixerBackbone`, and `TimeXerBackbone` (clean `M1` encoder) with zero quantile heads, zero scale heads, zero denorm math, and zero `forward_panel` loops.
   - Implemented `DirectIQFQuantileHead`, `LinearQuantileHead`, `AsymHARScaleHead`, `RevINSqrtHScaleHead`, `IdentityFusion`, `TimeMMDFusion` (pre-reconstruction `DirectIQF` logit fusion), `MSGCAFusion`, functional `apply_excess_loss_ogm_ge`, and unified `Stage1Forecaster` (`forward`, `forward_panel`, disjoint `parameter_groups()`) with zero `inspect.signature` probing and zero `self._latest_*` side-channels, keeping legacy modules untouched during Sprint R1 to prove exact equivalence first.

## Grounding
- Papers:
  - `[models/TSmodels/Linear.pdf | pp. 3-4 | Sec. 3.2]`, `[models/TSmodels/PatchTST.pdf | pp. 3-5 | Sec. 3]`, `[models/TSmodels/iTransformer.pdf | pp. 3-5 | Sec. 3]`, `[models/TSmodels/TimeMixer.pdf | pp. 4-6 | Sec. 3.1-3.3]`, `[models/TSmodels/TimeXer.pdf | pp. 4-6 | Eqs. (1)-(8)]`
  - `[models/multimodal/Ilse_2018_Attention_MIL.pdf | p. 4 | Eqs. (8)-(9)]`, `[models/multimodal/Lee_2019_Set_Transformer.pdf | pp. 3-4 | Eqs. (6)-(12)]`, `[models/multimodal/Sawhney_2022_HYPHEN_Hawkes.pdf | pp. 3-4 | Eq. (9)]`
  - `[models/multimodal/Time-MMD.pdf | pp. 7, 26 | Sec. 3, App. J]`, `[models/multimodal/MSGCA_2024_Multimodal_Gated_Cross_Attention.pdf | pp. 6-7 | Eqs. (10)-(14)]`, `[models/multimodal/Peng_2022_OGM_GE_Balanced_Multimodal.pdf | p. 4 | Eqs. (8)-(11)]`
  - `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | pp. 3-4 | Eq. (4)]`, `[models/probabilistic_finance/Liu_2025_Path_Dependent_Realized_Volatility_HAR_PD.pdf | pp. 5-6 | Eqs. (5)-(6)]`

## Rejected Alternatives
- **Simultaneous Refactor + Dead-Code Deletion:** Rejected; deleting legacy entrypoints before verifying 35-combo 5-step numerical parity would prevent direct bijective parameter transfer and bisection.
- **Per-Backbone Heads & `inspect.signature` Dispatch:** Rejected; caused `4,177`-LOC bloat in `timexer_qr.py` and fragile side-channel state (`self._latest_branch_preds`) during multimodal OGM-GE training.

## Verification Results
- `ruff`: `uv run ruff check src/stage1/ src/models/backbones/ src/data/embedding_providers.py src/models/text_mil.py tests/test_r1_*.py` — `0` errors.
- `mypy`: `uv run mypy src/stage1/ src/models/backbones/ src/data/embedding_providers.py src/models/text_mil.py tests/test_r1_*.py` (strict raw mode, no `--ignore-missing-imports`) — `0` errors across 21 files.
- `smoke-test`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -o "markers=smoke" -m smoke -q --tb=short` — **`490 passed, 74 deselected in 183.91s`** (`0` failures).
- `golden-parity`: `max|new_q_hat - golden_q_hat| = 0.000e+00` (`< 1e-6`), `max|new_sigma_h - golden_sigma_h| = 0.000e+00` (`< 1e-6`), `max|new_loss - golden_loss| = 0.000e+00` (`< 1e-6`), `max|new_grad_norms - golden_grad_norms| = 0.000e+00` (`< 1e-5`) across all 35 retained `(backbone, fusion, aggregator)` combinations $\times$ 5 optimization steps.

## Consequences
- Any external time-series backbone or HuggingFace/precomputed text embedding provider plugs into `Stage1Forecaster` via 1 class + decorator without touching fusion, heads, denormalization, or panel batching.
- **Sprint R2 Follow-Ups:** Wire modular `src/training/{builder,engine,evaluator,cli}.py` + composable Hydra configs (`63 -> ~14` YAMLs), prune superseded legacy modules/scripts/tests down to `src/ <= 10,500` LOC (including replacing `src/stage1/legacy_bridge.py` / legacy imports in `golden_snapshot.py` with frozen `.npz` parity checks), invoke `nn.Module.__call__` on `Stage1Forecaster` submodules for PyTorch forward-hook/LoRA compatibility, and cast `TimeMMDFusion` `x_text` dtype/device upfront.
