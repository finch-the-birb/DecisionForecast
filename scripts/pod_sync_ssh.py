#!/usr/bin/env python3
"""Synchronize local Runpod SSH Host aliases without leaking secrets."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
ALIAS = "runpod-active"
ALIAS_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
IDENTITY_FILE = "~/.ssh/id_ed25519_runpod"
CONFIG_PATH = Path.home() / ".ssh" / "config.d" / "runpod_active"
RUNPOD_CONFIG_PATH = Path.home() / ".runpod" / "config.toml"
POD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

POD_BY_ID_QUERY = """
query PodById($podId: String!) {
  pod(input: { podId: $podId }) {
    id
    desiredStatus
    runtime {
      ports { ip isIpPublic privatePort publicPort type }
    }
  }
}
"""

LIST_PODS_QUERY = """
query MyPods {
  myself {
    pods {
      id
      desiredStatus
      runtime {
        ports { ip isIpPublic privatePort publicPort type }
      }
    }
  }
}
"""

POD_STOP_MUTATION = """
mutation StopPod($input: PodStopInput!) {
  podStop(input: $input) {
    id
    desiredStatus
  }
}
"""

_STATUS_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SyncError(Exception):
    """Error carrying only static or redacted diagnostic text."""


def load_api_key(runpod_config_path: Path = RUNPOD_CONFIG_PATH) -> str:
    env_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_key:
        return env_key

    if not runpod_config_path.is_file():
        raise SyncError("RUNPOD_API_KEY is not set and ~/.runpod/config.toml was not found.")

    try:
        data = tomllib.loads(runpod_config_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SyncError("Failed to read or parse ~/.runpod/config.toml.") from exc

    for field in ("apikey", "api_key"):
        val = data.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise SyncError("No API key found in ~/.runpod/config.toml.")


def query_runpod_graphql(
    api_key: str,
    query: str,
    variables: dict[str, Any] | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    request = urllib.request.Request(
        RUNPOD_GRAPHQL_URL,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "DecisionForecast-PodSync/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            body_bytes = response.read()
    except urllib.error.HTTPError as exc:
        # Suppress exception chain and body so response payloads cannot leak secrets.
        raise SyncError(f"Runpod API returned HTTP {exc.code}.") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise SyncError("Network error while contacting Runpod API.") from None

    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SyncError("Invalid JSON response from Runpod API.") from None

    if not isinstance(parsed, dict) or parsed.get("errors"):
        raise SyncError("Runpod API returned an error response.")
    data = parsed.get("data")
    if not isinstance(data, dict):
        raise SyncError("Runpod API response is missing the data payload.")
    return data


def _validate_endpoint(raw_ip: Any, raw_port: Any) -> tuple[str, int] | None:
    if not isinstance(raw_ip, str) or not raw_ip.strip():
        return None
    try:
        validated_ip = str(ipaddress.ip_address(raw_ip.strip()))
    except ValueError:
        return None
    if isinstance(raw_port, bool) or not isinstance(raw_port, (int, str)):
        return None
    try:
        port = int(raw_port)
    except ValueError:
        return None
    return (validated_ip, port) if 1 <= port <= 65535 else None


def extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    runtime = pod.get("runtime")
    ports = runtime.get("ports") if isinstance(runtime, dict) else None
    if not isinstance(ports, list):
        return None

    fallback: tuple[str, int] | None = None
    for entry in ports:
        if not isinstance(entry, dict) or entry.get("privatePort") != 22:
            continue
        port_type = entry.get("type")
        if isinstance(port_type, str) and port_type.lower() != "tcp":
            continue
        endpoint = _validate_endpoint(entry.get("ip"), entry.get("publicPort"))
        if endpoint is None:
            continue
        if entry.get("isIpPublic") is True:
            return endpoint
        if fallback is None:
            fallback = endpoint
    return fallback


def _sanitize_status_token(raw: Any) -> str:
    if isinstance(raw, str):
        cleaned = raw.strip()
        if _STATUS_TOKEN_PATTERN.fullmatch(cleaned):
            return cleaned
    return "UNKNOWN"


def get_pod_status(api_key: str, pod_id: str) -> tuple[str, str]:
    """Return ``(pod_id, desired_status)`` via ``POD_BY_ID_QUERY`` without leaking secrets or endpoints."""
    if not POD_ID_PATTERN.match(pod_id):
        raise SyncError("Invalid --pod-id format.")
    pod = query_runpod_graphql(api_key, POD_BY_ID_QUERY, {"podId": pod_id}).get("pod")
    if not isinstance(pod, dict):
        raise SyncError(f"Pod '{pod_id}' was not found.")
    return pod_id, _sanitize_status_token(pod.get("desiredStatus"))


def stop_pod(api_key: str, pod_id: str) -> tuple[str, str]:
    """Stop a Runpod pod via GraphQL ``podStop`` without leaking secrets or endpoints."""
    if not POD_ID_PATTERN.match(pod_id):
        raise SyncError("Invalid --pod-id format.")
    stopped = query_runpod_graphql(
        api_key, POD_STOP_MUTATION, {"input": {"podId": pod_id}}
    ).get("podStop")
    if not isinstance(stopped, dict):
        raise SyncError(f"Pod '{pod_id}' could not be stopped.")
    return pod_id, _sanitize_status_token(stopped.get("desiredStatus"))


def resolve_pod_ssh(api_key: str, pod_id: str | None) -> tuple[str, str, int]:
    if pod_id is not None:
        if not POD_ID_PATTERN.match(pod_id):
            raise SyncError("Invalid --pod-id format.")
        pod = query_runpod_graphql(api_key, POD_BY_ID_QUERY, {"podId": pod_id}).get("pod")
        if not isinstance(pod, dict):
            raise SyncError(f"Pod '{pod_id}' was not found.")
        endpoint = extract_ssh_endpoint(pod)
        if endpoint is None:
            raise SyncError(f"Pod '{pod_id}' has no active public SSH (port 22) mapping.")
        return pod_id, endpoint[0], endpoint[1]

    myself = query_runpod_graphql(api_key, LIST_PODS_QUERY).get("myself")
    pods = myself.get("pods") if isinstance(myself, dict) else None
    if not isinstance(pods, list):
        raise SyncError("Unexpected pod list structure from Runpod API.")

    candidates: list[tuple[str, str, int]] = []
    for pod in pods:
        if not isinstance(pod, dict):
            continue
        cid = pod.get("id")
        if not isinstance(cid, str) or not POD_ID_PATTERN.match(cid):
            continue
        desired = str(pod.get("desiredStatus", "")).upper()
        if desired and desired != "RUNNING":
            continue
        endpoint = extract_ssh_endpoint(pod)
        if endpoint is not None:
            candidates.append((cid, endpoint[0], endpoint[1]))

    if not candidates:
        raise SyncError("No running Runpod pod with public SSH (port 22) found.")
    if len(candidates) > 1:
        raise SyncError("Multiple running pods with SSH found; pass --pod-id explicitly.")
    return candidates[0]


def validate_ssh_alias(alias: str) -> str:
    """Validate and trim an SSH Host alias to prevent SSH config injection."""
    cleaned = alias.strip()
    if not ALIAS_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Invalid SSH alias format; expected ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$."
        )
    return cleaned


def resolve_ssh_config_path(alias: str = ALIAS, config_dir: Path | None = None) -> Path:
    """Map a validated SSH alias to its atomic config file under ``config_dir``."""
    validated_alias = validate_ssh_alias(alias)
    filename = re.sub(r"[^A-Za-z0-9_]", "_", validated_alias)
    base_dir = Path(config_dir) if config_dir is not None else (Path.home() / ".ssh" / "config.d")
    return base_dir / filename


def write_ssh_config_atomic(
    config_path: Path,
    ip: str,
    port: int,
    *,
    alias: str = ALIAS,
) -> None:
    validated_alias = validate_ssh_alias(alias)
    content = (
        f"Host {validated_alias}\n"
        f"    HostName {ip}\n"
        f"    Port {port}\n"
        "    User root\n"
        f"    IdentityFile {IDENTITY_FILE}\n"
        "    StrictHostKeyChecking accept-new\n"
    )
    parent = config_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        os.chmod(parent, 0o700)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{config_path.name}_", dir=str(parent))
    except OSError as exc:
        raise SyncError("Failed to prepare SSH config.d directory.") from exc

    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, config_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise SyncError("Failed to write SSH alias configuration file.") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync a local Runpod SSH Host alias in config.d without leaking IPs."
    )
    parser.add_argument(
        "pod_id",
        nargs="?",
        default=None,
        help="Target Runpod pod ID (optional if one running SSH pod exists).",
    )
    parser.add_argument(
        "--pod-id",
        dest="pod_id_flag",
        default=None,
        help="Target Runpod pod ID (optional flag alias for positional pod_id).",
    )
    parser.add_argument(
        "--alias",
        default=ALIAS,
        help=f"SSH Host alias to write (default: {ALIAS}).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Target SSH config.d directory (default: ~/.ssh/config.d).",
    )
    action_group = parser.add_mutually_exclusive_group()
    action_group.add_argument(
        "--status",
        action="store_true",
        help="Print only the pod desiredStatus without touching SSH config or printing IPs.",
    )
    action_group.add_argument(
        "--stop",
        action="store_true",
        help="Stop the specified pod via Runpod GraphQL podStop mutation without printing secrets.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if (
            args.pod_id is not None
            and args.pod_id_flag is not None
            and args.pod_id != args.pod_id_flag
        ):
            raise SyncError("Conflicting positional pod_id and --pod-id arguments.")
        target_pod_id: str | None = (
            args.pod_id if args.pod_id is not None else args.pod_id_flag
        )
        if args.status:
            if target_pod_id is None:
                raise SyncError("--status requires an explicit pod ID.")
            api_key = load_api_key()
            pod_id, desired_status = get_pod_status(api_key, target_pod_id)
            print(f"OK: Pod {pod_id} status={desired_status}")
            return 0
        if args.stop:
            if target_pod_id is None:
                raise SyncError("--stop requires an explicit pod ID.")
            api_key = load_api_key()
            pod_id, desired_status = stop_pod(api_key, target_pod_id)
            print(f"OK: Stopped pod {pod_id} desiredStatus={desired_status}")
            return 0
        validated_alias = validate_ssh_alias(args.alias)
        config_path = resolve_ssh_config_path(validated_alias, args.config_dir)
        api_key = load_api_key()
        pod_id, ip, port = resolve_pod_ssh(api_key, target_pod_id)
        write_ssh_config_atomic(config_path, ip, port, alias=validated_alias)
    except (SyncError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"OK: SSH alias '{validated_alias}' synced for pod {pod_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
