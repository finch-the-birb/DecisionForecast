# ADR-018: Framework-Aligned Stage 1 Publication Figures, Tracked Report Mirror, and Russian `README.md` Overhaul

- **Date:** 2026-12-11
- **Status:** Accepted
- **Sprint:** Sprint 4.17 (`docs/specs/SPEC-SPRINT-4.17-VISUALS-README-AND-REPORT-SYNC.md`)

## Context
Following completion of the 5-seed `N = 300` Stage 1 benchmark (`stage1_oos_paper_c300_s{42,123,456,789,2024}`), the 18-model structural/multimodal ablation (`stage1_oos_s416_ablation_c300_s42`), and `Articles/text/Драфт_отчета_v7.md` (`HEAD = d399cc7`), three publication and reproducibility gaps remained before freezing `v1.0-paper-stage1-pre-refactor`:
1. `Articles/` is gitignored, making the Stage 1 scientific report inaccessible from the tracked GitHub repository.
2. No deterministic script generated publication-grade 300 DPI `.png` + vector `.svg` figures directly from `oos_report.json` (or reconstructed smooth predictive density "bells" $f(y) = (d\hat{Q}(\tau)/d\tau)^{-1}$ with shaded `5% VaR`/`ES` tails from Fold-2 predictions) without internal sprint code tags (`s415`, `s416`, `msgca`, `ewma_full`).
3. `README.md` still described the legacy `N = 61`, `L = 96`, `TimeXer-only` pipeline.

## Decision
Executed three file-isolated parallel tasks + Mode C pre-merge audit (`src/` and `configs/` untouched; `SPEC-STAGE1-FRAMEWORK-REFACTOR.md` remains queued next):
1. **Tracked Report Mirror & Dual Asset Layout (`t1-s417a-report`, `7ac90ef`):** Mirrored `Articles/text/Драфт_отчета_v7.md` to tracked `docs/report/Отчет_QR.md` with relative `figures/fig{1..5}_*.png` embeds (synced byte-identically back to `Драфт_отчета_v7.md` while keeping `Драфт_отчета_v6.md` untouched) and ignored `artifacts/figures_data/` in `.gitignore`.
2. **Reproducible Figure Generator & Fold-2 Showcase Exporter (`t2-s417b-figures`, `58a9975`):** Added `scripts/generate_report_figures.py` (`--mode {local,bells,export-showcase}`) and `scripts/export_showcase_bells.py`:
   - `--mode local`: renders `fig1_framework_architecture` (depicting `Plug-In TSBackbone`, `Plug-In EmbeddingProvider`, and `Plug-In TextBagAggregator`), `fig2_benchmark_5seed_c300`, `fig3_horizon_profile_dm`, `fig4_mcs_heatmap_5seed`, and `fig5_ablations_summary` in 300 DPI `.png` + `.svg` into `docs/report/figures/` and `Articles/text/figures/` with Russian academic labels and zero raw code tokens.
   - `--mode bells` & `export_showcase_bells.py`: exports `< 5 MB` Fold-2 calibrated/raw quantiles (`stitch_calibrated_oos_folds`, `score_scale_mode="sigma"`, `tail_mode="endpoint_only"`, `gamma=0.0`) and reconstructs smooth monotone PDFs $f(y) = (d\hat{Q}(\tau)/d\tau)^{-1}$ via `scipy.interpolate.PchipInterpolator` with exact composite `trapezoidal_es` (`beta=0.05`) and 60-day `h=1` quantile corridors (`fig6_quantile_bells_and_corridors`).
3. **`README.md` Overhaul (`t3-s417c-readme`, `507cb11`):** Rewrote `README.md` in clean Russian for `N = 300`, `L = 60`, `H = 10`, `Q = 15`, embedding `fig1` and `fig2`, the 5-seed Highlights Table, prominent link to `docs/report/Отчет_QR.md`, verified CLI commands, and regression smoke tests (`tests/test_sprint417_*.py`).

## Grounding
- Paper(s): `[models/architecture_audit/Park_Gasthaus_2022_IQF_NonCrossing_Quantile_Functions.pdf | page 5]`; `[models/TSmodels/Gasthaus_2019_Spline_Quantile_RNN.pdf | pages 2-3 | Eqs. (1), (5)]`.
- Project Specs: `docs/specs/SPEC-SPRINT-4.17-VISUALS-README-AND-REPORT-SYNC.md` (§1–§4); `docs/specs/SPEC-STAGE1-FRAMEWORK-REFACTOR.md` (§2).

## Rejected Alternatives
- **Committing multi-hundred-MB raw Fold-2 `.pt` tensors to Git:** Rejected in favor of gitignored `artifacts/figures_data/bells_fold2_s42.npz` (`< 5 MB`, `K_sel = 5` tickers) exported in ~10 min on 1× RTX 4090.
- **Unweighted arithmetic mean over left-tail quantiles for Fig 6 ES shading:** Rejected during Mode C audit in favor of `src.evaluation.stage1_scoring.trapezoidal_es` matching Eq. (2) of `Отчет_QR.md`.

## Verification Results
- `ruff` & `mypy`: `0` errors across `scripts/generate_report_figures.py`, `scripts/export_showcase_bells.py`, and `tests/test_sprint417_*.py`.
- `visual & mirror audit`: All 5 PNGs visually inspected (`0` overlapping/clipped labels, `0` raw code tokens); `10/10` `.png`/`.svg` files + `Отчет_QR.md` byte-identical across `docs/report/` and `Articles/text/`.
- `smoke-test`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 150 uv run pytest -o "markers=smoke" -m smoke -q --tb=short` -> `452 passed, 74 deselected` (`0` diffs in `src/` or `configs/`).

## Consequences
Ready for optional ~10-min 1× RTX 4090 Fold-2 showcase export (`artifacts/figures_data/bells_fold2_s42.npz` -> `fig6`), followed by tagging `v1.0-paper-stage1-pre-refactor` and executing `SPEC-STAGE1-FRAMEWORK-REFACTOR.md`.
