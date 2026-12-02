# Sprint 3 Task Report: `t1-run-summary-envelope`

- **Branch:** `sprint-3/t1-run-summary-envelope`
- **Task ID:** `t1-run-summary-envelope`
- **Allowed Paths:**
  - `src/utils/run_summary.py`
  - `tests/test_run_summary_smoke.py`
  - `docs/reports/sprint-3/task-t1-run-summary-envelope.md`

## Summary of Changes

Implemented `src/utils/run_summary.py` providing the deterministic `summary.json` envelope writer and exception/metric helpers strictly matching `.agent/skills/05-remote-experiments/references/metrics-contract.md` and `scripts/compare_runs.py`:

- `VALID_STATUSES`: `frozenset({"ok", "failed", "oom"})`.
- `resolve_git_sha(repo_root: Path | None = None) -> str`: resolves 12-char commit SHA via `git rev-parse --short=12 HEAD`, falling back to `"unknown"` when git is unavailable or the directory is not a git repository.
- `sanitize_flat_metrics(metrics: Mapping[str, Any]) -> tuple[dict[str, float | int | bool | None], bool]`: coerces 0D PyTorch tensors and NumPy arrays/scalars to native Python primitives (`float`, `int`, `bool`, `None`), detects `NaN`/`Inf`/`-Inf` returning `has_non_finite=True`, and replaces non-finite floats with `None` so JSON output is strict RFC 8259 (`allow_nan=False`).
- `classify_exception_status(exc: BaseException) -> str`: classifies `MemoryError`, `torch.cuda.OutOfMemoryError` / `torch.OutOfMemoryError`, and `"out of memory"` error messages as `"oom"`, otherwise `"failed"`.
- `write_run_summary(...) -> Path`: validates `run_id` and `status in VALID_STATUSES`, builds the minimal envelope `{run_id, git_sha, status, nan_detected, metrics}` with `nan_detected = bool(nan_detected or has_non_finite)`, and atomically writes `runs_dir / run_id / "summary.json"` via `tempfile.mkstemp` + `os.fsync` + `os.replace`.

Added `tests/test_run_summary_smoke.py` (marked `@pytest.mark.smoke`, writing exclusively to `tmp_path`) verifying scalar coercion, non-finite detection, RFC 8259 strict parsing, exception classification, `scripts.compare_runs.load_run_summary` status labels (`OK`, `INVALID (nan)`, `OOM`, `FAILED`), and `scripts.compare_runs.build_markdown_table`.

## Grounding

- `.agent/skills/05-remote-experiments/references/metrics-contract.md` | Minimal Envelope Schema & Agnostic Aggregation
- `scripts/compare_runs.py` | `load_run_summary`, `_resolve_status_label`, `build_markdown_table`

## Verification

1. **Ruff check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with ruff ruff check src/utils/run_summary.py tests/test_run_summary_smoke.py | head -n 60
   ```
   Output: `All checks passed!` (exit code `0`)

2. **Mypy type check:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run --with mypy mypy --ignore-missing-imports src/utils/run_summary.py | head -n 60
   ```
   Output: `Success: no issues found in 1 source file` (exit code `0`)

3. **Smoke tests:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -o "markers=smoke" -m smoke tests/test_run_summary_smoke.py -q --tb=short
   ```
   Output: `6 passed in 1.89s` (exit code `0`)

4. **Full test suite:**
   ```bash
   UV_PROJECT_ENVIRONMENT=/home/finch/dev/DecisionForecast/.venv uv run pytest -q --tb=short
   ```
   Output: `142 passed, 35 warnings in 13.54s` (exit code `0`)
