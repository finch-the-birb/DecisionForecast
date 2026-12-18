"""Declarative Stage 1 experiment matrix generator and resume-safe CLI runner."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from src.utils.run_summary import resolve_git_sha

log = logging.getLogger("run_stage1_matrix")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX_PATH = REPO_ROOT / "configs" / "matrices" / "stage1_ablation.yaml"
ECONOMETRIC_SCRIPT = Path("scripts/run_stage1_econometric.py")
DEFAULT_FOLDS: tuple[int, ...] = (1, 2, 3)
DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2024)


@dataclass(frozen=True)
class Stage1ModelSpec:
    """Declarative specification for one Stage 1 model or ablation cell."""

    name: str
    group: str
    runner: Literal["neural", "econometric"] = "neural"
    overrides: tuple[str, ...] = ()
    description: str = ""
    econometric_model: str | None = None
    ticker_set: str = "paper_clean_300"
    folds: tuple[int, ...] = DEFAULT_FOLDS
    seeds: tuple[int, ...] = DEFAULT_SEEDS


@dataclass(frozen=True)
class Stage1Job:
    """Concrete deterministic execution unit for one ``(spec, fold[, seed])``."""

    run_id: str
    spec_name: str
    group: str
    runner: Literal["neural", "econometric"]
    fold: int
    seed: int | None
    ticker_set: str
    command: tuple[str, ...]
    output_dir: Path
    summary_path: Path


def _parse_tokens(raw_tokens: Sequence[str] | None) -> list[str] | None:
    if not raw_tokens:
        return None
    return [p.strip() for tok in raw_tokens for p in str(tok).split(",") if p.strip()] or None


def load_matrix_specs(
    matrix_path: Path | str = DEFAULT_MATRIX_PATH,
    *,
    groups: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
) -> list[Stage1ModelSpec]:
    """Load and filter declarative ``Stage1ModelSpec`` entries from a matrix YAML file."""
    path = Path(matrix_path)
    if not path.is_file():
        raise FileNotFoundError(f"Matrix YAML not found at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("groups"), Mapping):
        raise TypeError(f"Matrix YAML at {path} must contain a top-level 'groups' mapping")

    defs = raw["defaults"] if isinstance(raw.get("defaults"), Mapping) else {}
    def_ticker = str(defs.get("ticker_set", "paper_clean_300"))
    def_folds = tuple(int(f) for f in defs.get("folds", DEFAULT_FOLDS))
    def_seeds = tuple(int(s) for s in defs.get("seeds", DEFAULT_SEEDS))

    groups_map: Mapping[str, Any] = raw["groups"]
    req_groups = [g.strip() for g in groups if g.strip()] if groups else list(groups_map.keys())
    unknown = [g for g in req_groups if g not in groups_map]
    if unknown:
        raise ValueError(f"Unknown matrix group(s) {unknown}; available: {list(groups_map.keys())}")

    specs: list[Stage1ModelSpec] = []
    seen_names: set[str] = set()
    for g_name in req_groups:
        g_cfg = groups_map[g_name]
        if not isinstance(g_cfg, Mapping) or not isinstance(g_cfg.get("specs"), list):
            raise TypeError(f"Group {g_name!r} in {path} must define a 'specs' list")
        g_ticker = str(g_cfg.get("ticker_set", def_ticker))
        g_folds = tuple(int(f) for f in g_cfg.get("folds", def_folds))
        g_seeds = tuple(int(s) for s in g_cfg.get("seeds", def_seeds))
        g_desc = str(g_cfg.get("description", ""))

        for entry in g_cfg["specs"]:
            if not isinstance(entry, Mapping) or "name" not in entry:
                raise ValueError(f"Invalid spec entry in group {g_name!r}: {entry!r}")
            name = str(entry["name"]).strip()
            if name in seen_names:
                continue
            runner_raw = str(entry.get("runner", "neural")).strip().lower()
            if runner_raw not in ("neural", "econometric"):
                raise ValueError(f"Unsupported runner {runner_raw!r} on spec {name!r}")
            runner: Literal["neural", "econometric"] = "econometric" if runner_raw == "econometric" else "neural"
            seen_names.add(name)
            em = entry.get("econometric_model")
            specs.append(Stage1ModelSpec(
                name=name, group=g_name, runner=runner,
                overrides=tuple(str(ov) for ov in entry.get("overrides", ())),
                description=str(entry.get("description", g_desc)),
                econometric_model=str(em) if em else None,
                ticker_set=str(entry.get("ticker_set", g_ticker)),
                folds=tuple(int(f) for f in entry.get("folds", g_folds)),
                seeds=tuple(int(s) for s in entry.get("seeds", g_seeds)),
            ))

    if models:
        by_name = {s.name: s for s in specs}
        req_models = [m.strip() for m in models if m.strip()]
        missing = [m for m in req_models if m not in by_name]
        if missing:
            raise ValueError(f"Unknown model spec(s) {missing}; available: {list(by_name.keys())}")
        specs = [by_name[m] for m in dict.fromkeys(req_models)]
    return specs


def _shas_match(actual_sha: str, expected_sha: str) -> bool:
    a, e = actual_sha.strip().lower(), expected_sha.strip().lower()
    return bool(a and e and a != "unknown" and e != "unknown" and (a.startswith(e) or e.startswith(a)))


def is_run_completed(
    summary_path: Path, *, expected_git_sha: str | None = None, allow_mixed_sha: bool = False
) -> bool:
    """Return True if ``summary.json`` exists with ``status=='ok'``, ``nan_detected==False``, and matching SHA."""
    if not summary_path.is_file():
        return False
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or str(payload.get("status", "")).lower() != "ok":
        return False
    if payload.get("nan_detected") is not False:
        return False
    if expected_git_sha is not None and not allow_mixed_sha and not _shas_match(str(payload.get("git_sha", "")), expected_git_sha):
        return False
    metrics = payload.get("metrics")
    return not isinstance(metrics, dict) or all(not (isinstance(v, float) and not math.isfinite(v)) for v in metrics.values())


def build_stage1_matrix_jobs(
    *,
    matrix_path: Path | str = DEFAULT_MATRIX_PATH,
    groups: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    ticker_set: str | None = None,
    folds: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    data_root: Path | str = Path("Data/FNSPID"),
    runs_dir: Path | str = Path("artifacts/runs"),
    outputs_root: Path | str = Path("outputs/stage1_matrix"),
    python_executable: str = sys.executable,
    extra_hydra_overrides: Sequence[str] = (),
    extra_econometric_args: Sequence[str] = (),
) -> list[Stage1Job]:
    """Expand declarative ``Stage1ModelSpec`` entries into concrete ``Stage1Job`` commands."""
    specs = load_matrix_specs(matrix_path, groups=groups, models=models)
    data_root_p, runs_dir_p, out_root_p = Path(data_root), Path(runs_dir), Path(outputs_root)
    ov_folds = tuple(int(f) for f in folds) if folds is not None else None
    ov_seeds = tuple(int(s) for s in seeds) if seeds is not None else None

    jobs: list[Stage1Job] = []
    for spec in specs:
        eff_ticker = ticker_set if ticker_set is not None else spec.ticker_set
        eff_folds = ov_folds if ov_folds is not None else spec.folds
        eff_seeds = ov_seeds if ov_seeds is not None else spec.seeds
        data_grp = "data=c300" if eff_ticker == "paper_clean_300" else "data=c100"

        for fold in eff_folds:
            if spec.runner == "econometric":
                run_id = f"{spec.name}_{eff_ticker}_fold{fold}"
                out_dir = out_root_p / run_id
                cmd = (python_executable, str(ECONOMETRIC_SCRIPT), "--model", spec.econometric_model or spec.name, *spec.overrides, "--data-root", str(data_root_p), "--ticker-set", eff_ticker, "--fold", str(fold), "--output-dir", str(out_dir), "--run-id", run_id, "--runs-dir", str(runs_dir_p), *(str(a) for a in extra_econometric_args))
                jobs.append(Stage1Job(run_id, spec.name, spec.group, "econometric", fold, None, eff_ticker, cmd, out_dir, runs_dir_p / run_id / "summary.json"))
            else:
                for seed in eff_seeds:
                    run_id = f"{spec.name}_{eff_ticker}_fold{fold}_s{seed}"
                    out_dir = out_root_p / run_id
                    cmd = (python_executable, "-m", "src.training.cli", data_grp, *spec.overrides, f"data.root={data_root_p}", f"data.ticker_set={eff_ticker}", f"data.fold={fold}", f"train.seed={seed}", f"paths.output_dir={out_dir}", f"paths.checkpoint_dir={out_dir / 'checkpoints'}", f"paths.runs_dir={runs_dir_p}", f"experiment.run_id={run_id}", *(str(ov) for ov in extra_hydra_overrides))
                    jobs.append(Stage1Job(run_id, spec.name, spec.group, "neural", fold, seed, eff_ticker, cmd, out_dir, runs_dir_p / run_id / "summary.json"))
    return jobs


def partition_resume_jobs(
    jobs: Sequence[Stage1Job], *, expected_git_sha: str | None = None, allow_mixed_sha: bool = False
) -> tuple[list[Stage1Job], list[Stage1Job]]:
    """Split jobs into ``(pending, skipped)`` based on completed ``summary.json`` envelopes."""
    pending: list[Stage1Job] = []
    skipped: list[Stage1Job] = []
    for job in jobs:
        (skipped if is_run_completed(job.summary_path, expected_git_sha=expected_git_sha, allow_mixed_sha=allow_mixed_sha) else pending).append(job)
    return pending, skipped


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Declarative Stage 1 YAML matrix runner.")
    p.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX_PATH, help="Path to matrix YAML.")
    p.add_argument("--groups", "--group", dest="groups", nargs="+", default=None, help="Matrix group names.")
    p.add_argument("--models", nargs="+", default=None, help="Model spec names.")
    p.add_argument("--ticker-set", choices=("dev", "paper", "paper_clean", "paper_clean_300"), default=None)
    p.add_argument("--folds", nargs="+", default=None, help="Fold IDs (1 2 3).")
    p.add_argument("--seeds", nargs="+", default=None, help="Neural seeds.")
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("FNSPID_ROOT", "Data/FNSPID")))
    p.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    p.add_argument("--outputs-root", type=Path, default=Path("outputs/stage1_matrix"))
    p.add_argument("--dry-run", action="store_true", help="Print plan without executing (default).")
    p.add_argument("--execute", action="store_true", help="Execute pending jobs with single-SHA check.")
    p.add_argument("--extra-hydra-override", action="append", default=[])
    p.add_argument("--extra-econometric-arg", action="append", default=[])
    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--allow-mixed-sha", action="store_true", default=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.dry_run and args.execute:
        parser.error("Cannot specify both --dry-run and --execute")

    folds = [int(f) for f in (_parse_tokens(args.folds) or ())] or None
    seeds = [int(s) for s in (_parse_tokens(args.seeds) or ())] or None
    jobs = build_stage1_matrix_jobs(
        matrix_path=args.matrix, groups=_parse_tokens(args.groups), models=_parse_tokens(args.models),
        ticker_set=args.ticker_set, folds=folds, seeds=seeds, data_root=args.data_root,
        runs_dir=args.runs_dir, outputs_root=args.outputs_root,
        extra_hydra_overrides=args.extra_hydra_override, extra_econometric_args=args.extra_econometric_arg,
    )
    head_sha = resolve_git_sha(REPO_ROOT)
    pending, skipped = partition_resume_jobs(jobs, expected_git_sha=None if args.allow_mixed_sha else head_sha, allow_mixed_sha=bool(args.allow_mixed_sha))

    for job in skipped:
        print(f"SKIP {job.run_id} ({job.summary_path})")
    for job in pending:
        print(f"RUN  {job.run_id} :: {shlex.join(job.command)}")
    log.info("Matrix plan: total=%d pending=%d skipped=%d execute=%s", len(jobs), len(pending), len(skipped), bool(args.execute))
    if not args.execute:
        return 0
    if not args.allow_mixed_sha and head_sha == "unknown":
        raise RuntimeError("Cannot --execute without a valid git SHA (use --allow-mixed-sha to override)")

    failures = 0
    for idx, job in enumerate(pending, start=1):
        if not args.allow_mixed_sha and resolve_git_sha(REPO_ROOT) != head_sha:
            raise RuntimeError(f"HEAD git SHA changed mid-matrix ({head_sha} -> {resolve_git_sha(REPO_ROOT)})")
        log.info("[%d/%d] Running %s", idx, len(pending), job.run_id)
        if subprocess.run(list(job.command), cwd=REPO_ROOT, check=False).returncode != 0:
            failures += 1
            if args.stop_on_error:
                break
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
