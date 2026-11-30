# Project: DecisionForecast Static Thesis Audit

## Scope & Pattern
- Single-cycle Project Pattern (Step 2B Iteration Loop) following completed Phase 0 Survey (3 parallel Explorers: `survey_1`, `survey_2`, `survey_3`).
- Deliverables:
  1. Complete static audit report covering **R1** (Repo map, Git history & file dates, Actual vs Legacy split, Actual tree, Legacy archiving), **R2** (5 artifact nodes with verified paths/symbols/snippets), **R3** (Code vs Theory validation against `Драфт_отчета_v5.md`, `Диплом.md`, `Articles/notes/01..03`, 3 reference solutions, 4 check directions, outdated `decisionforecast-ops/rules/AGENTS.md` guardrail), **R4** (5–7 files to attach + prioritized rewrite/todo roadmap), saved to a markdown file in the repository (`AUDIT_REPORT_2026-11-21.md` or `docs/audit/...` — let's check best path, e.g. `Articles/notes/03_experiments_and_audit/Аудит_репозитория_2026-11-21.md` or root `AUDIT_REPORT.md` — wait: root `AUDIT_REPORT_2026-11-21.md` is cleanest and unmistakably visible!).
  2. Safe archiving of truly standalone/unreferenced legacy deletion candidates into an archive folder/zip (`archive/legacy_candidates_2026-11-21/` + manifest) without breaking active Python imports or `configs/config.yaml`, and without permanent deletion.

## Survey Synthesis Summary (Verified by 3 Explorers)
- **Git state:** Branch `feat/phase2-timexer` at `3a78ead` (`2026-10-13`); `Articles/` edited later (`2026-11-07`–`2026-11-13`).
- **Actual core:** `TimeXerHierarchicalMLP` (`c1_hierarchical_mlp_quantile.yaml`), `QuantileHead` (`torch.sort`), `pinball_loss`, `fnspid_dual_ts`, `walk_forward.py`, `selective_norm.py`, `text_compact.py` (15D), `conformal.py` (ACI), `garch_baseline.py`, `scripts/paper_economic_eval.py`.
- **Major Code vs Theory & Reference Solution Gaps:**
  - Lookahead / operational hazards: `fnspid_dual_ts.yaml:11` points to 1,105-byte stub signature; `cache/text_compact/{ticker}.parquet` lacks fold suffix; UTC `.normalize()` news bucketing lacks `16:00 America/New_York` cutoff; `paper_economic_eval.py:442-446` `step_days` union-calendar indexing bug; `conformal.py` multi-ticker `alpha_t` bleed & 1-step vs `H=7` lag mismatch; `train.py:611` undefined `model_variant` (`NameError`), `train.py:682-694` omits `quantiles` in `compute_loss`.
  - Features & Exogenous: TreeSHAP (530-col pool -> 30) still active in `selection.py`; 0 occurrences of `SPY`, `^GSPC`, `VIX`; no 4-group orthogonal basis.
  - Quantile & Baselines: Only `TimeXerHierarchicalMLP` outputs `[B, H, 3]` (`[0.1, 0.5, 0.9]`, vs `v5` `Q=15`); all 12 other models/baselines are `[B, H]` point-only; `PatchTST` and `QR-Ridge` do not exist; `WQL` and `Patton` losses do not exist.
  - FinBERT & Fusion: Uses `ProsusAI/finbert` 3 logits -> 5D + 10D k-means over `FinLang` 768D, `T1` mean pooling only, unregularized `nn.Linear(15, d_model)`. No Layer 11 / Scalar Mix 9–12, no `768->16` LayerNorm/Dropout bottleneck, no `Gated Attention MIL` (`T2`), no `Time-MMD Late Fusion` wrapper (which `v5` and `Диплом.md` also reject in favor of TimeXer Cross-Attention).
  - Calibration, Tests & Portfolio: No `CQR`; no Kupiec, Christoffersen, DM, Giacomini–White, HMP, MCS, CRPS; offline ETO Top-K SNR heuristic only (no Mahalanobis SOCP, no `cvxpylayers`, no `LoRA`).
  - Outdated Guardrail: `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5` restricts scope to MSE/MAE and forbids downstream trading/backtesting.
  - Experiment Tables Hygiene: `Сводная_таблица_экспериментов.md` (`B1..P11.1`, §§1.3, 2, 3) & `Анализ_SOTA_...` are outdated MSE/MAE; `Протокол_оценки_и_абляции.md` §§3–4 are synthetic templates; only `P12.1..P13.1` & §§1.1–1.2 are executed QR runs (still with `Q=3, T=60`, not `v5`'s `Q=15, L=96`).

## Work Plan (Iteration 1)
1. **Explorer (Iteration 1 Gap-Check & Import-Graph Audit):** Verify exact import/reference graph for all legacy archiving candidates (which files have zero live imports/references and can be safely moved to `archive/legacy_candidates_2026-11-21/` without breaking `src/` or `configs/config.yaml`), reconcile `walk_forward.py` dates vs `agent-handoff/2026-10-14_1200` report, and verify all exact file paths/line numbers for the final report.
2. **Worker:** Safely move unreferenced standalone legacy candidates into `archive/legacy_candidates_2026-11-21/` (preserving directory layout + `MANIFEST.md` documenting why each was archived and listing coupled legacy modules kept in place with import dependencies), and write the comprehensive final audit report to `AUDIT_REPORT_2026-11-21.md` at repo root.
3. **2 Reviewers + 2 Challengers + 1 Forensic Auditor (Parallel Gate):**
   - Independently verify every file path, symbol, line number, config value, git hash, and theory reference in `AUDIT_REPORT_2026-11-21.md` against the actual repo & `Articles/`.
   - Verify no active imports/configs were broken by archiving and no permanent deletions occurred.
   - Verify strict static audit compliance (no training/pipeline runs) and all R1–R4 Acceptance Criteria.
