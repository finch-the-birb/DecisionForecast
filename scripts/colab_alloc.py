#!/usr/bin/env python3
"""Allocate a Google Colab GPU runtime with a strict minimum GPU floor and shape probing."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

GPU_LADDER: tuple[str, ...] = ("H100", "A100", "G4", "L4", "T4")
SESSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ALIAS_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
HIGH_MEM_FIRST_GPUS = frozenset({"A100", "H100"})
ALWAYS_HIGH_MEM_GPUS = frozenset({"T4"})
SINGLE_SHAPE_GPUS = frozenset({"L4", "G4"})


class AllocError(Exception):
    """Error carrying only clean, secret-free diagnostic text."""


def normalize_gpu(raw: str) -> str:
    cleaned = raw.strip().upper()
    if cleaned not in GPU_LADDER:
        raise ValueError(f"Unsupported GPU '{raw}'. Expected one of: {', '.join(GPU_LADDER)}.")
    return cleaned


def validate_session_name(session: str) -> str:
    cleaned = session.strip()
    if not SESSION_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Invalid session name; expected ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$."
        )
    return cleaned


def resolve_colab_binary(override: str | None = None) -> str:
    if override is not None:
        candidate = override.strip()
        if not candidate or any(ord(ch) < 32 for ch in candidate):
            raise AllocError("Invalid --colab-bin path.")
        return candidate
    found = shutil.which("colab")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise AllocError("Could not locate `colab` CLI. Install via `uv tool install google-colab-cli`.")


def build_tier_plan(preferred_gpu: str, min_gpu: str) -> list[str]:
    start_idx = GPU_LADDER.index(preferred_gpu)
    end_idx = GPU_LADDER.index(min_gpu)
    if end_idx < start_idx:
        raise ValueError(
            f"--min-gpu ({min_gpu}) cannot be higher tier than --gpu ({preferred_gpu})."
        )
    return list(GPU_LADDER[start_idx : end_idx + 1])


def shape_variants_for_gpu(gpu: str) -> list[bool]:
    """Return ordered list of `high_mem` booleans to probe for a GPU tier."""
    if gpu in HIGH_MEM_FIRST_GPUS:
        return [True, False]
    if gpu in ALWAYS_HIGH_MEM_GPUS:
        return [True]
    if gpu in SINGLE_SHAPE_GPUS:
        return [False]
    return [False]


def list_active_sessions(colab_bin: str) -> list[str]:
    proc = subprocess.run(
        [colab_bin, "sessions"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    lines = [line.strip() for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    return [line for line in lines if line.startswith("[") and "Variant:" in line]


def classify_failure(output: str) -> str:
    lower = output.lower()
    if "412" in lower or "precondition failed" in lower or "too many active sessions" in lower:
        return "412_PRECONDITION"
    if "http 503" in lower or "503 service unavailable" in lower:
        return "503_CAPACITY"
    if "http 502" in lower or "http 504" in lower:
        return "5XX_BACKEND"
    if "timed out" in lower or "readtimeout" in lower:
        return "TIMEOUT"
    if "http 400" in lower or "rejected accelerator" in lower:
        return "400_UNSUPPORTED"
    if "http 401" in lower or "http 403" in lower:
        return "AUTH_ERROR"
    return "UNKNOWN_ERROR"


def try_allocate_once(
    *,
    colab_bin: str,
    session: str,
    gpu: str,
    high_mem: bool,
    timeout_sec: int,
) -> tuple[bool, str]:
    cmd = [colab_bin, "new", "--gpu", gpu, "-s", session]
    if high_mem:
        cmd.append("--high-mem")
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(timeout_sec)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_sec + 30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"

    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode == 0:
        return True, "OK"
    return False, classify_failure(combined)


def sync_ssh_alias(session: str, alias: str, identity: str | None) -> None:
    if not ALIAS_PATTERN.fullmatch(alias.strip()):
        raise AllocError("Invalid --sync-alias format.")
    sync_script = Path(__file__).resolve().parent / "colab_sync_ssh.py"
    cmd = [sys.executable, str(sync_script), "--session", session, "--alias", alias]
    if identity:
        cmd.extend(["--identity", identity])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
        raise AllocError(f"Allocated session '{session}', but SSH alias sync failed: {detail}")
    if proc.stdout.strip():
        print(proc.stdout.strip())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Allocate a Colab GPU runtime with a strict --min-gpu floor "
            "(never silently downgrades to T4 unless --min-gpu T4 is passed)."
        )
    )
    parser.add_argument("-s", "--session", required=True, help="Target Colab session name.")
    parser.add_argument(
        "--gpu",
        default="A100",
        help=f"Preferred top GPU tier (default: A100; choices: {', '.join(GPU_LADDER)}).",
    )
    parser.add_argument(
        "--min-gpu",
        default=None,
        help="Minimum acceptable GPU tier floor (default: same as --gpu; strict, no downgrade).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Allocation attempts per (gpu, shape) candidate (default: 3).",
    )
    parser.add_argument(
        "--backoff",
        type=int,
        default=15,
        help="Sleep seconds between failed capacity attempts (default: 15).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-attempt COLAB_CLI_REQUEST_TIMEOUT in seconds (default: 120).",
    )
    parser.add_argument(
        "--sync-alias",
        default=None,
        help="Optional SSH Host alias to update via scripts/colab_sync_ssh.py on success.",
    )
    parser.add_argument(
        "-i",
        "--identity",
        default=None,
        help="Optional SSH identity path forwarded to colab_sync_ssh.py.",
    )
    parser.add_argument(
        "--colab-bin",
        default=None,
        help="Explicit path to the `colab` binary (default: auto-detect).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned probe sequence without calling Colab.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        session = validate_session_name(args.session)
        preferred_gpu = normalize_gpu(args.gpu)
        min_gpu = normalize_gpu(args.min_gpu) if args.min_gpu is not None else preferred_gpu
        if args.retries < 1 or args.backoff < 0 or args.timeout < 10:
            raise ValueError("--retries >= 1, --backoff >= 0, and --timeout >= 10 are required.")
        tiers = build_tier_plan(preferred_gpu, min_gpu)
        candidates: list[tuple[str, bool]] = [
            (gpu, hm) for gpu in tiers for hm in shape_variants_for_gpu(gpu)
        ]

        if args.dry_run:
            plan_str = ", ".join(
                f"{gpu}{'(high-mem)' if hm else '(std)'}" for gpu, hm in candidates
            )
            print(f"DRY_RUN: session='{session}' plan=[{plan_str}] retries={args.retries} backoff={args.backoff}s")
            return 0

        colab_bin = resolve_colab_binary(args.colab_bin)
        active = list_active_sessions(colab_bin)
        active_gpus = [line for line in active if "Variant: GPU" in line]
        if active_gpus:
            raise AllocError(
                "An active GPU session already exists on Colab (limit is 1 concurrent GPU; "
                "new GPU allocation will fail with HTTP 412). Stop the existing GPU session "
                f"explicitly first: {active_gpus[0]}"
            )

        for gpu, high_mem in candidates:
            shape_lbl = "high-mem" if high_mem else "standard"
            for attempt in range(1, args.retries + 1):
                print(
                    f"TRY: session='{session}' gpu={gpu} shape={shape_lbl} "
                    f"attempt={attempt}/{args.retries}",
                    flush=True,
                )
                ok, reason = try_allocate_once(
                    colab_bin=colab_bin,
                    session=session,
                    gpu=gpu,
                    high_mem=high_mem,
                    timeout_sec=args.timeout,
                )
                if ok:
                    status_lines = list_active_sessions(colab_bin)
                    matched = next((ln for ln in status_lines if f"[{session}]" in ln), "")
                    print(f"OK: Allocated session='{session}' gpu={gpu} shape={shape_lbl}")
                    if matched:
                        print(f"NODE: {matched}")
                    if args.sync_alias:
                        sync_ssh_alias(session, args.sync_alias, args.identity)
                    return 0

                print(f"FAIL: gpu={gpu} shape={shape_lbl} attempt={attempt}/{args.retries} reason={reason}", flush=True)
                if reason == "412_PRECONDITION":
                    raise AllocError(
                        "HTTP 412 Precondition Failed: another GPU runtime is active or "
                        "temporary account allocation limit reached. Check `colab sessions`."
                    )
                if reason in ("400_UNSUPPORTED", "AUTH_ERROR"):
                    break
                # Reconcile server state in case timeout left an orphan session
                if reason == "TIMEOUT":
                    post_active = list_active_sessions(colab_bin)
                    if any(f"[{session}]" in ln for ln in post_active):
                        print(f"OK: Session '{session}' became active on server after timeout.")
                        if args.sync_alias:
                            sync_ssh_alias(session, args.sync_alias, args.identity)
                        return 0
                if attempt < args.retries and args.backoff > 0:
                    time.sleep(args.backoff)

        raise AllocError(
            f"Could not allocate any GPU in [{', '.join(tiers)}] (floor --min-gpu={min_gpu}). "
            "Refusing to downgrade below --min-gpu. Check regional capacity (e.g. VPN/US route "
            "vs Asia `ass1a0`), test in https://colab.research.google.com/ once, or ask the user "
            "before lowering --min-gpu."
        )
    except (AllocError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
