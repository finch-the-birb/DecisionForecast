#!/usr/bin/env python3
"""Metric-agnostic Markdown table generator for summary.json, oos_report.json, and stage2_report.json."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

DEFAULT_RUNS_DIR = Path("artifacts/runs")
SEED_SUFFIX_RE = re.compile(r"_s\d+$")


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


def _format_mean_std(values: list[float]) -> str:
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.6g}"
    return f"{statistics.mean(values):.6g} ± {statistics.stdev(values):.4g}"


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


def discover_paths(specs: list[str] | None, default_filename: str = "summary.json") -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        norm = candidate.resolve()
        if norm not in seen and candidate.is_file():
            seen.add(norm)
            resolved.append(candidate)

    if not specs:
        if DEFAULT_RUNS_DIR.is_dir():
            for path in sorted(DEFAULT_RUNS_DIR.glob(f"*/{default_filename}")):
                _add(path)
        return resolved

    for spec in specs:
        matches = sorted(glob.glob(spec))
        for path in [Path(m) for m in matches] if matches else [Path(spec)]:
            _add(path / default_filename if path.is_dir() else path)
    return resolved


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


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
            if _is_finite_number(val):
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


def _summarize_group_shas(members: list[RunSummary], valid: list[RunSummary]) -> str:
    source = valid if valid else members
    unique_shas = sorted({m.git_sha for m in source if m.git_sha and m.git_sha != "—"})
    if not unique_shas:
        return "—"
    if len(unique_shas) == 1:
        if unique_shas[0].lower() == "unknown":
            return f"UNKNOWN({unique_shas[0]})"
        return unique_shas[0]
    return f"MIXED({len(unique_shas)}):{','.join(unique_shas)}"


def build_seed_aggregated_table(
    runs: list[RunSummary],
    metric_keys: list[str] | None = None,
    sort_by: str | None = None,
) -> str:
    if not runs:
        return "_No run summaries found._"

    grouped: dict[str, list[RunSummary]] = {}
    for run in runs:
        base_id = SEED_SUFFIX_RE.sub("", run.run_id)
        grouped.setdefault(base_id, []).append(run)

    columns = (
        sorted({k for run in runs for k in run.metrics})
        if metric_keys is None
        else metric_keys
    )

    rows_data: list[tuple[str, str, int, int, dict[str, list[float]]]] = []
    for group_id, members in grouped.items():
        valid = [m for m in members if m.status_label == "OK"]
        invalid_count = len(members) - len(valid)
        sha_label = _summarize_group_shas(members, valid)
        metric_vals: dict[str, list[float]] = {}
        for col in columns:
            vals = [float(m.metrics[col]) for m in valid if col in m.metrics and _is_finite_number(m.metrics[col])]
            if vals:
                metric_vals[col] = vals
        rows_data.append((group_id, sha_label, len(valid), invalid_count, metric_vals))

    if sort_by is None:
        rows_data.sort(key=lambda item: item[0])
    else:
        rows_data.sort(
            key=lambda item: (
                0 if sort_by in item[4] else 1,
                statistics.mean(item[4][sort_by]) if sort_by in item[4] else 0.0,
                item[0],
            )
        )

    headers = ["group_id", "git_shas", "n_ok", "n_invalid", *columns]
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for group_id, sha_label, n_ok, n_invalid, metric_vals in rows_data:
        row = [
            _escape_md(group_id),
            _escape_md(sha_label),
            str(n_ok),
            str(n_invalid),
            *(_format_mean_std(metric_vals.get(col, [])) for col in columns),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_oos_report_table(
    paths: list[Path],
    metric_keys: list[str] | None = None,
    sort_by: str | None = None,
) -> str:
    if not paths:
        return "_No oos_report.json files found._"

    by_model: dict[str, dict[str, list[float]]] = {}
    model_counts: dict[str, int] = {}
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, dict):
            continue
        for model_name, metrics in models.items():
            if not isinstance(metrics, dict):
                continue
            mkey = str(model_name)
            model_counts[mkey] = model_counts.get(mkey, 0) + 1
            bucket = by_model.setdefault(mkey, {})
            for k, v in metrics.items():
                if _is_finite_number(v):
                    bucket.setdefault(str(k), []).append(float(v))

    if not by_model:
        return "_No valid model entries found in oos_report.json._"

    columns = (
        sorted({k for m in by_model.values() for k in m})
        if metric_keys is None
        else metric_keys
    )
    model_names = sorted(
        by_model,
        key=lambda name: (
            (0, statistics.mean(by_model[name][sort_by]), name)
            if sort_by and sort_by in by_model[name]
            else (1, 0.0, name)
        ),
    )

    headers = ["model", "n_reports", *columns]
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for name in model_names:
        row = [
            _escape_md(name),
            str(model_counts[name]),
            *(_format_mean_std(by_model[name].get(col, [])) for col in columns),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_stage2_report_table(
    paths: list[Path],
    metric_keys: list[str] | None = None,
    sort_by: str | None = None,
    cal_level: str | None = None,
) -> str:
    if not paths:
        return "_No stage2_report.json files found._"

    meta_fields = {"strategy_name", "cal_level", "cost_bps", "rebalance_every", "mean_mode"}
    by_strategy: dict[str, dict[str, list[float]]] = {}
    counts: dict[str, int] = {}

    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        portfolios = payload.get("portfolios") if isinstance(payload, dict) else None
        if not isinstance(portfolios, list):
            continue
        for entry in portfolios:
            if not isinstance(entry, dict):
                continue
            entry_cal = str(entry.get("cal_level", "")).strip()
            if cal_level is not None and entry_cal != cal_level:
                continue
            strat = str(entry.get("strategy_name") or "unknown").strip()
            cost = entry.get("cost_bps")
            reb = entry.get("rebalance_every")
            mmode = entry.get("mean_mode")
            key_parts = [strat]
            if entry_cal:
                key_parts.append(entry_cal)
            if cost is not None:
                key_parts.append(f"c{cost}")
            if reb is not None:
                key_parts.append(f"r{reb}")
            if mmode:
                key_parts.append(str(mmode))
            skey = " | ".join(key_parts)
            counts[skey] = counts.get(skey, 0) + 1
            bucket = by_strategy.setdefault(skey, {})
            for k, v in entry.items():
                if k in meta_fields:
                    continue
                if _is_finite_number(v):
                    bucket.setdefault(str(k), []).append(float(v))

    if not by_strategy:
        return "_No valid portfolio entries found in stage2_report.json._"

    columns = (
        sorted({k for m in by_strategy.values() for k in m})
        if metric_keys is None
        else metric_keys
    )
    strat_names = sorted(
        by_strategy,
        key=lambda name: (
            (0, statistics.mean(by_strategy[name][sort_by]), name)
            if sort_by and sort_by in by_strategy[name]
            else (1, 0.0, name)
        ),
    )

    headers = ["strategy", "n_reports", *columns]
    lines = [
        "| " + " | ".join(_escape_md(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for name in strat_names:
        row = [
            _escape_md(name),
            str(counts[name]),
            *(_format_mean_std(by_strategy[name].get(col, [])) for col in columns),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Markdown tables from summary.json, oos_report.json, or stage2_report.json."
    )
    parser.add_argument(
        "--runs",
        "--summary-glob",
        dest="runs",
        nargs="+",
        default=None,
        help="Summary paths, run dirs, or globs.",
    )
    parser.add_argument(
        "--oos-report",
        nargs="+",
        default=None,
        help="One or more oos_report.json paths, run dirs, or globs (aggregates across seeds).",
    )
    parser.add_argument(
        "--stage2-report",
        nargs="+",
        default=None,
        help="One or more stage2_report.json paths, run dirs, or globs (aggregates portfolios across seeds).",
    )
    parser.add_argument(
        "--cal-level",
        default=None,
        help="Optional cal_level filter for --stage2-report.",
    )
    parser.add_argument(
        "--aggregate-seeds",
        action="store_true",
        help="Group summary.json runs by stripping trailing `_s<seed>` and report mean ± std.",
    )
    parser.add_argument("--sort-by", default=None, help="Metric key to sort by.")
    parser.add_argument("--metrics", default=None, help="Comma-separated metric keys to display.")
    args = parser.parse_args(argv)

    metric_keys = (
        [k.strip() for k in args.metrics.split(",") if k.strip()]
        if args.metrics is not None
        else None
    )

    if args.stage2_report is not None:
        s2_paths = discover_paths(args.stage2_report, default_filename="stage2_report.json")
        print(
            build_stage2_report_table(
                s2_paths,
                metric_keys=metric_keys,
                sort_by=args.sort_by,
                cal_level=args.cal_level,
            )
        )
        return 0

    if args.oos_report is not None:
        oos_paths = discover_paths(args.oos_report, default_filename="oos_report.json")
        print(build_oos_report_table(oos_paths, metric_keys=metric_keys, sort_by=args.sort_by))
        return 0

    runs = [load_run_summary(p) for p in discover_paths(args.runs, default_filename="summary.json")]
    if args.aggregate_seeds:
        print(build_seed_aggregated_table(runs, metric_keys=metric_keys, sort_by=args.sort_by))
    else:
        print(build_markdown_table(runs, metric_keys=metric_keys, sort_by=args.sort_by))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
