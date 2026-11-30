---
name: worker-task
description: Execute one isolated Neon worker task from docs/sprint-plan.json within strict file, grounding, architecture, and verification gates.
---

# `/worker-task`

Follow these 5 steps sequentially for your assigned `task_id` in `docs/sprint-plan.json`:

1. **Scope & Contract Check:**
   - Read your task entry (`task_id`, `branch_name`, `allowed_paths`, `forbidden_paths`, `interface_contract`, `grounding_refs`) from `docs/sprint-plan.json`.
   - Never edit any file outside `allowed_paths` or inside `forbidden_paths` (never touch `docs/STATE.md`, `pyproject.toml`, or shared `__init__.py` unless explicitly granted in `allowed_paths`).

2. **Literature Grounding:**
   - Load `.agent/skills/01-literature-grounding/SKILL.md`.
   - Verify every formula, normalization, loss, or architectural detail via `pdf-rag` MCP (`search_papers`, `read_paper_page`) and any listed reference repository. Do not guess equations.

3. **Build (Karpathy Guidelines):**
   - Load `.agent/skills/02-ml-architecture/SKILL.md` (and `references/tensor-contracts.md` / `references/anti-leakage.md` when applicable).
   - Implement minimal, flat, readable PyTorch/Python code strictly matching `interface_contract`, with explicit shape comments and `assert x.shape == (...)` checks.

4. **Verification Gate (Mandatory):**
   - Load `.agent/skills/03-verification-gate/SKILL.md` (and `references/smoke-test-spec.md` if writing/running a smoke test).
   - Run `ruff`, `mypy`, and the synthetic 1-batch smoke test (`batch_size=2`, `num_workers=0`, checking shapes, `backward()`, finite loss, and finite non-zero gradients).
   - **Hard rule:** Do NOT report completion or commit if any check fails. Respect the 2-attempt error circuit breaker from `.agent/rules/quota-guardrails.md`.

5. **Report & Atomic Commit:**
   - Write your concise task report to `docs/reports/sprint-<N>/task-<task_id>.md` (changes made, grounding citations, exact verification commands & outputs).
   - Load `.agent/skills/04-governance-adr/references/git-protocol.md` and create an atomic Conventional Commit (`What:`, `Grounding:`, `Verified:`).
