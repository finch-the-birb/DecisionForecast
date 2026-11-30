## 2026-11-21T18:06:14Z

You are Iteration-1 Explorer 1 (Legacy Import-Graph & Safe Archiving Audit).

MANDATORY FIRST STEP:
Read `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\ORIGINAL_REQUEST.md` and `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_orchestrator_r1\PROJECT.md` in full before starting.
Also read `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_1\analysis.md` (§1.3–§1.4) and `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_survey_2\analysis.md` (§4.2).

Your Identity & Workspace:
- Working directory: `c:\Users\finch\dev\DecisionForecast`
- Your state folder: `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_1`
- Write `BRIEFING.md`, `progress.md`, `analysis.md`, and `handoff.md` ONLY in your state folder. Do NOT modify any repository files.

Strict Constraints:
- STRICTLY STATIC AUDIT: Do NOT run training, pipelines, or modify/move/delete repo files yourself.
- Cite exact relative paths, line numbers, and import/config references.

Your Task:
Determine EXACTLY which legacy files in `src/`, `configs/`, `scripts/`, `notebooks/`, `tests/`, `data/`, and `agent-handoff/` can be **safely moved** into `archive/legacy_candidates_2026-11-21/` WITHOUT breaking Python imports (`src/training/train.py`, `src/models/__init__.py`, `src/models/timexer_hierarchical.py`, active tests) or Hydra root config (`configs/config.yaml`) or active `fnspid_dual_ts` / `c1_hierarchical_mlp_quantile` execution.
Specifically check:
1. Read `src/models/__init__.py`, `src/training/train.py` (imports & `build_model` / `explain` references), `src/models/timexer_hierarchical.py` (imports), `configs/config.yaml`, `configs/data/fnspid_dual_ts.yaml`, `configs/model/c1_hierarchical_mlp_quantile.yaml`.
2. For EVERY candidate listed in Survey 1 §1.4 & Survey 2 §4.2, check incoming references (`Select-String` across `src/`, `configs/`, `scripts/`, `tests/`):
   - Group A (**Safe Standalone Move**): Files with ZERO incoming references from active code/configs/active tests (e.g., unused model YAMLs like `c1_hierarchical_penalties_*.yaml`, `c1_hierarchical_mlp_delta_*.yaml`, `c1_compact.yaml`, `timexer_selected.yaml`, `c1_factored.yaml`, `c1_inverted.yaml`, `c1_late_fusion.yaml`, `c1_dual*.yaml`, `c1_hierarchical.yaml`, `c1_hierarchical_*fft.yaml`, `c1_hierarchical_delta.yaml`, `configs/data/fnspid_selected.yaml`, `configs/README.md`, `notebooks/fnspid_streaming.ipynb`, `scripts/load_fnspid.py`, `scripts/precache_text_embeddings.py`, `scripts/generate_*diagram*.py`, `src/evaluation/ablation.py`, `src/evaluation/ablation_table.py`, legacy `agent-handoff/` folders? Wait — check whether `agent-handoff/` is git-tracked history vs `scripts/purge_agent_handoff_history.*`, and check `data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` vs `configs/data/fnspid_dual_ts.yaml:11`!).
   - Group B (**Coupled Legacy — Keep in Place Until Decoupled, Document in Archive Manifest**): Files still imported by `src/training/train.py`, `src/models/__init__.py`, `src/models/timexer_hierarchical.py`, or referenced by `configs/config.yaml` (e.g. `configs/model/a.yaml`, `configs/explain/default.yaml`, `src/models/timexer_dual.py`, `src/models/timexl_a.py`, etc.).
3. Propose the exact archiving strategy for the Worker (e.g., `archive/legacy_candidates_2026-11-21/` containing moved Group A files preserving relative paths + `MANIFEST.md` listing both Group A moved files and Group B coupled legacy files, and check `.gitignore` to ensure `archive/` isn't accidentally ignored or broken).

Save your verified mapping and exact move plan in `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_1\analysis.md` and `handoff.md`, then notify parent via `send_message`.
