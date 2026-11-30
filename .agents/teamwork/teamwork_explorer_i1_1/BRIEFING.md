# BRIEFING — 2026-11-21T18:14:00Z

## Mission
Perform a strictly static import-graph and reference audit across `src/`, `configs/`, `scripts/`, `notebooks/`, `tests/`, `data/`, and `agent-handoff/` to partition all legacy archiving candidates into Group A (Safe Standalone Move) vs. Group B (Coupled Legacy — Keep in Place) and produce an exact archiving strategy for `archive/legacy_candidates_2026-11-21/`.

## 🔒 My Identity
- Archetype: Explorer (Iteration-1 Explorer 1)
- Roles: Investigation, Synthesis
- Working directory: `c:\Users\finch\dev\DecisionForecast`
- State folder: `c:\Users\finch\dev\DecisionForecast\.agents\teamwork\teamwork_explorer_i1_1`
- Original parent: `b5dd7985-b580-4a49-b905-fa365eaa146a`
- Milestone: Iteration 1 — Legacy Import-Graph & Safe Archiving Audit

## 🔒 Key Constraints
- STRICTLY STATIC AUDIT: Do NOT run training, pipelines, or modify/move/delete repo files.
- Write `BRIEFING.md`, `progress.md`, `analysis.md`, and `handoff.md` ONLY in `.agents/teamwork/teamwork_explorer_i1_1`.
- Cite exact relative paths, line numbers, and import/config references verified directly from repository files.

## Current Parent
- Conversation ID: `b5dd7985-b580-4a49-b905-fa365eaa146a`
- Updated: `2026-11-21T18:14:00Z`

## Investigation State
- **Explored paths**: `src/models/__init__.py`, `src/training/train.py`, `src/models/timexer_hierarchical.py`, `src/models/timexer_hierarchical_mlp.py`, `src/models/timexer_dual.py`, `src/evaluation/__init__.py`, `src/evaluation/ablation*.py`, `src/explain/{__init__,h3,run}.py`, `src/data/{dataset,paths,selected_pipeline,walk_forward}.py`, `configs/config.yaml`, `configs/data/{fnspid,fnspid_dual_ts,fnspid_selected}.yaml`, `configs/model/c1_hierarchical_mlp_quantile.yaml`, `configs/explain/default.yaml`, `configs/README.md`, `scripts/{load_fnspid,precache_text_embeddings,paper_economic_eval,generate_corridor_comparison_plots}.py`, `scripts/purge_agent_handoff_history.{ps1,sh}`, `data/FNSPID/cache/selected_signatures/`, `agent-handoff/`, `.gitignore`, `pyproject.toml`, and all 38 `tests/test_*.py` files.
- **Key findings**:
  - `src/models/`: ZERO Group A files; all 16 legacy model/backbone/head/prototype files are imported at module top-level (directly or transitively) by `src/models/__init__.py` and `src/training/train.py` (Group B).
  - `src/evaluation/ablation.py` is Group B (imported by `src/evaluation/__init__.py:3` on any `src.evaluation.*` import); `src/evaluation/ablation_table.py` is Group A.
  - `src/explain/{__init__,bank,faithfulness,h3,projection}.py` are Group B (`train.py:16,32,965`); `src/explain/run.py` is Group A.
  - `configs/model/a.yaml` & `configs/explain/default.yaml` are Group B (`configs/config.yaml:5,7`); the other 31 legacy `configs/model/*.yaml`, `configs/data/fnspid_selected.yaml`, and `configs/README.md` are Group A *provided* the 19 coupled legacy `tests/test_*.py` files are co-moved to `archive/legacy_candidates_2026-11-21/tests/`.
  - `data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` are Group B (coupled to `configs/data/fnspid_dual_ts.yaml:11` and gitignored under `/data/`).
  - `.gitignore:22` uses unanchored `notebooks/`, which will ignore `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` unless anchored to `/notebooks/`.
- **Unexplored areas**: None within scope.

## Key Decisions Made
- Co-move the 19 legacy `tests/test_*.py` files alongside the 31 legacy model YAMLs + `fnspid_selected.yaml` into `archive/legacy_candidates_2026-11-21/` so `uv run pytest` (`testpaths = ["tests"]`) remains 100% green on the 19 remaining active tests.
- Keep `src/evaluation/ablation.py`, `src/explain/{__init__,bank,faithfulness,h3,projection}.py`, all 16 legacy `src/models/*.py` modules, `configs/model/a.yaml`, `configs/explain/default.yaml`, `src/features/selection.py`, and `data/FNSPID/cache/selected_signatures/paper_fold1_signature{,_30ts}.json` in Group B until decoupled.

## Artifact Index
- `DISPATCH.md` — Dispatch message log
- `BRIEFING.md` — Persistent working memory
- `progress.md` — Liveness heartbeat log
- `analysis.md` — Complete import-graph & archiving audit
- `handoff.md` — 5-component Handoff Report
