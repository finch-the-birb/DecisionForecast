---
name: sprint-orchestrator
description: Manage an Agile sprint lifecycle in Plan & Split or Merge & Handoff mode for Neon parallel workers.
---

# `/sprint-orchestrator`

Load `.agent/skills/00-orchestration/SKILL.md` first. Select **Mode A** (start of sprint) or **Mode B** (end of sprint) based on the user's request and current `docs/STATE.md` / `docs/sprint-plan.json`.

---

## Mode A: Plan & Split (Sprint Start)

1. **Audit:**
   - Read `docs/STATE.md` and `docs/NEXT_STEP.md`.
   - Run baseline checks (quiet, truncated output):
     ```bash
     uv run ruff check . | head -n 60
     uv run mypy src/ | head -n 60
     uv run pytest -m smoke -q --tb=short
     ```
     *(If `ruff`, `mypy`, or the `smoke` pytest marker are not yet configured in the environment, record that explicitly in the audit note rather than mutating `pyproject.toml` unasked.)*

2. **Requirements & Grounding:**
   - Clarify the sprint objective and acceptance criteria.
   - Load `.agent/skills/01-literature-grounding/SKILL.md`. Query local papers exclusively via the `pdf-rag` MCP (`list_papers`, `search_papers`, `read_paper_page`) and verify against reference author repositories if applicable.

3. **DAG Slicing:**
   - Load `.agent/skills/00-orchestration/references/dag-slicing.md`.
   - Decompose the sprint into **2–4 strictly non-overlapping tasks** for Neon.
   - Write `docs/sprint-plan.json` containing for each task:
     - `task_id`, `branch_name`, `depends_on`
     - `allowed_paths` (disjoint file lists across parallel workers)
     - `forbidden_paths` (always include `docs/STATE.md`, `pyproject.toml`, shared `__init__.py` files, and other tasks' `allowed_paths`)
     - `interface_contract` (exact function/class signatures, dtypes, and tensor shapes)
     - `grounding_refs` (verified `[filename | page X]` citations)

4. **Dispatch Workers (In-Chat Subagents):**
   - For tasks with no unmet `depends_on` in `docs/sprint-plan.json`, launch parallel subagents directly in this conversation using `invoke_subagent`:
     - `TypeName`: `"self"` (so workers inherit write, terminal, and MCP tools).
     - `Workspace`: `"share"` (isolated working copy sharing git storage, or `"branch"` if full clone isolation is needed).
     - `Role`: concise role name including `task_id` (e.g., `Worker <task_id>`).
     - `Prompt`: self-contained task prompt instructing the worker to follow `.agents/skills/worker-task/SKILL.md` for its `task_id`, respect `allowed_paths`/`forbidden_paths`, run the verification gate, and report back its branch/commit and verification output.
   - Stop calling tools after launching a batch and wait for subagent notifications; when a dependency finishes, launch the next unblocked tasks.
   - *(Fallback: only output copy-paste prompts for external sessions if the user explicitly asks for manual dispatch.)*

---

## Mode B: Merge & Handoff (Sprint End)

1. **Collect & Verify Integration:**
   - Inspect worker branches/commits and verify zero file conflicts outside each task's `allowed_paths`.
   - Run global verification (truncated output):
     ```bash
     uv run ruff check . | head -n 60
     uv run mypy src/ | head -n 60
     uv run pytest -m smoke -q --tb=short
     ```

2. **Author Sprint ADR:**
   - Read worker reports from `docs/reports/sprint-<N>/`.
   - Load `.agent/skills/04-governance-adr/SKILL.md` and `references/adr-template.md`.
   - Create a single `docs/adr/ADR-XXX-<slug>.md` capturing context, decision, paper/repo citations, rejected alternatives, and verification results.

3. **Update Project State:**
   - Update `docs/STATE.md` with current module status, verified invariants, and remaining backlog. Keep `docs/STATE.md` **<= 150 lines**.

4. **Generate Handoff (`docs/NEXT_STEP.md`):**
   - Load `.agent/skills/00-orchestration/references/handoff-prompt.md`.
   - Write `docs/NEXT_STEP.md` and **echo its final handoff block directly to chat**, containing:
     - What was completed in the current sprint.
     - What remains in the backlog (delta).
     - A **ready-to-copy, self-contained prompt** for launching the next iteration (so the user can paste it or say *"Приступай к следующей итерации по `docs/NEXT_STEP.md`"*).
