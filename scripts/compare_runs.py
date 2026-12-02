#!/usr/bin/env python3
"""Metric-agnostic Markdown table generator for artifacts/runs/*/summary.json."""

from __future__ import annotations

import argparse
import glob
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_RUNS_DIR = Path("artifacts/runs")


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    git_sha: str
    status_label: str
    metrics: dict[str, Any]


def _escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _format_metric_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, int)):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        return f"{value:.6g}"
    return _escape_md(str(value))


def _resolve_status_label(raw_status: str, nan_detected: bool, metrics: dict[str, Any]) -> str:
    has_non_finite = nan_detected or any(
        isinstance(v, float) and not math.isfinite(v) for v in metrics.values()
    )
    normalized = raw_status.strip().lower()
    if normalized == "ok" and not has_non_finite:
        return "OK"
    if has_non_finite:
        return "INVALID (nan)" if normalized in ("", "ok") else f"INVALID ({normalized}, nan)"
    if normalized == "oom":
        return "OOM"
    if normalized == "failed":
        return "FAILED"
    return f"INVALID ({normalized or 'unknown'})"


def load_run_summary(path: Path) -> RunSummary:
    fallback_id = path.parent.name if path.name == "summary.json" else path.stem
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return RunSummary(fallback_id, "—", "INVALID (corrupt)", {})

    if not isinstance(payload, dict):
        return RunSummary(fallback_id, "—", "INVALID (corrupt)", {})

    run_id = str(payload.get("run_id") or fallback_id).strip()
    git_sha_raw = payload.get("git_sha")
    git_sha = str(git_sha_raw).strip()[:12] if git_sha_raw else "—"
    raw_status = str(payload.get("status", "unknown"))
    nan_detected = bool(payload.get("nan_detected", False))

    raw_metrics = payload.get("metrics")
    if raw_metrics is None:
        return RunSummary(run_id, git_sha, _resolve_status_label(raw_status, nan_detected, {}), {})
    if not isinstance(raw_metrics, dict):
        return RunSummary(run_id, git_sha, "INVALID (corrupt)", {})

    metrics = {str(k): v for k, v in raw_metrics.items()}
    return RunSummary(run_id, git_sha, _resolve_status_label(raw_status, nan_detected, metrics), metrics)


def discover_summary_paths(run_specs: list[str] | None) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        norm = candidate.resolve()
        if norm not in seen and candidate.is_file():
            seen.add(norm)
            resolved.append(candidate)

    if not run_specs:
        if DEFAULT_RUNS_DIR.is_dir():
            for path in sorted(DEFAULT_RUNS_DIR.glob("*/summary.json")):
                _add(path)
        return resolved

    for spec in run_specs:
        matches = sorted(glob.glob(spec))
        for path in [Path(m) for m in matches] if matches else [Path(spec)]:
            _add(path / "summary.json" if path.is_dir() else path)
    return resolved


def build_markdown_table(
    runs: list[RunSummary],
    metric_keys: list[str] | None = None,
    sort_by: str | None = None,
) -> str:
    if not runs:
        return "_No run summaries found._"

    columns = (
        sorted({k for run in runs for k in run.metrics})
        if metric_keys is None
        else metric_keys
    )

    if sort_by is None:
        ordered = sorted(runs, key=lambda r: r.run_id)
    else:
        def _sort_key(run: RunSummary) -> tuple[Any, ...]:
            val = run.metrics.get(sort_by)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return (0, float(val), run.run_id)
            return (1, str(val) if val is not None else "", run.run_id)

        ordered = sorted(runs, key=_sort_key)

    headers = ["run_id", "git_sha", "status", *columns]
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for run in ordered:
        row = [
            _escape_md(run.run_id),
            _escape_md(run.git_sha),
            _escape_md(run.status_label),
            *(_format_metric_value(run.metrics[col]) if col in run.metrics else "—" for col in columns),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown comparison table from Runpod summary.json artifacts."
    )
    parser.add_argument("--runs", nargs="+", default=None, help="Summary paths, run dirs, or globs.")
    parser.add_argument("--sort-by", default=None, help="Metric key to sort by (default: run_id).")
    parser.add_argument("--metrics", default=None, help="Comma-separated metric keys to display.")
    args = parser.parse_args(argv)

    metric_keys = (
        [k.strip() for k in args.metrics.split(",") if k.strip()]
        if args.metrics is not None
        else None
    )
    runs = [load_run_summary(p) for p in discover_summary_paths(args.runs)]
    print(build_markdown_table(runs=runs, metric_keys=metric_keys, sort_by=args.sort_by))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
