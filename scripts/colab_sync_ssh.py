#!/usr/bin/env python3
"""Synchronize local Google Colab SSH Host alias without leaking secrets."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ALIAS = "colab-active"
ALIAS_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SESSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
IDENTITY_FILE = "~/.ssh/id_ed25519_runpod"


class SyncError(Exception):
    """Error carrying only static or redacted diagnostic text."""


def validate_ssh_alias(alias: str) -> str:
    """Validate and trim an SSH Host alias to prevent SSH config injection."""
    cleaned = alias.strip()
    if not ALIAS_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Invalid SSH alias format; expected ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$."
        )
    return cleaned


def validate_session_name(session: str) -> str:
    """Validate a Colab CLI session name to prevent ProxyCommand injection."""
    cleaned = session.strip()
    if not SESSION_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Invalid Colab session name; expected ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$."
        )
    return cleaned


def validate_identity_path(identity: str) -> str:
    """Validate an SSH identity path (no control chars or newlines)."""
    cleaned = identity.strip()
    if not cleaned or any(ord(ch) < 32 or ch in "\r\n" for ch in cleaned):
        raise ValueError("Invalid SSH identity path.")
    return cleaned


def resolve_colab_binary(override: str | None = None) -> str:
    """Locate the `colab` executable so OpenSSH ProxyCommand works under minimal PATH."""
    if override is not None:
        candidate = override.strip()
        if not candidate or any(ord(ch) < 32 for ch in candidate):
            raise SyncError("Invalid --colab-bin path.")
        return candidate

    found = shutil.which("colab")
    if found:
        return found

    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)

    raise SyncError(
        "Could not find `colab` CLI on PATH or at ~/.local/bin/colab. "
        "Install with `uv tool install google-colab-cli`."
    )


def resolve_ssh_config_path(alias: str = ALIAS, config_dir: Path | None = None) -> Path:
    """Map a validated SSH alias to its atomic config file under ``config_dir``."""
    validated_alias = validate_ssh_alias(alias)
    filename = re.sub(r"[^A-Za-z0-9_]", "_", validated_alias)
    base_dir = Path(config_dir) if config_dir is not None else (Path.home() / ".ssh" / "config.d")
    return base_dir / filename


def build_ssh_config_content(
    *,
    alias: str,
    session: str,
    colab_bin: str,
    identity: str = IDENTITY_FILE,
    force: bool = False,
) -> str:
    """Render an OpenSSH config stanza using `colab ssh --proxy-mode`."""
    validated_alias = validate_ssh_alias(alias)
    validated_session = validate_session_name(session)
    validated_identity = validate_identity_path(identity)

    proxy_argv = [
        colab_bin,
        "ssh",
        "--proxy-mode",
        "-s",
        validated_session,
        "-i",
        os.path.expanduser(validated_identity),
    ]
    if force:
        proxy_argv.append("--force")

    proxy_cmd = shlex.join(proxy_argv)
    return (
        f"Host {validated_alias}\n"
        "    HostName colab-runtime\n"
        "    User root\n"
        f"    IdentityFile {validated_identity}\n"
        "    IdentitiesOnly yes\n"
        "    BatchMode yes\n"
        "    StrictHostKeyChecking no\n"
        "    UserKnownHostsFile /dev/null\n"
        "    LogLevel ERROR\n"
        f"    ProxyCommand {proxy_cmd}\n"
    )


def write_ssh_config_atomic(config_path: Path, content: str) -> None:
    """Atomically write a 0600 SSH config file inside a 0700 directory."""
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
        description="Sync a local Google Colab SSH Host alias in ~/.ssh/config.d without secrets."
    )
    parser.add_argument(
        "session_pos",
        nargs="?",
        default=None,
        help="Active Colab CLI session name (positional).",
    )
    parser.add_argument(
        "-s",
        "--session",
        dest="session_flag",
        default=None,
        help="Active Colab CLI session name (flag alias for positional session).",
    )
    parser.add_argument(
        "--alias",
        default=ALIAS,
        help=f"SSH Host alias to write (default: {ALIAS}).",
    )
    parser.add_argument(
        "-i",
        "--identity",
        default=IDENTITY_FILE,
        help=f"SSH private key path for Colab auth (default: {IDENTITY_FILE}).",
    )
    parser.add_argument(
        "--colab-bin",
        default=None,
        help="Explicit path to the `colab` binary (default: auto-detect).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Append --force to ProxyCommand (kills stale remote sshd sessions on reconnect).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Target SSH config.d directory (default: ~/.ssh/config.d).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if (
            args.session_pos is not None
            and args.session_flag is not None
            and args.session_pos != args.session_flag
        ):
            raise SyncError("Conflicting positional session and --session arguments.")
        target_session = (
            args.session_pos if args.session_pos is not None else args.session_flag
        )
        if not target_session:
            raise SyncError("Missing required Colab session name (pass --session <name>).")

        validated_alias = validate_ssh_alias(args.alias)
        validated_session = validate_session_name(target_session)
        colab_bin = resolve_colab_binary(args.colab_bin)
        config_path = resolve_ssh_config_path(validated_alias, args.config_dir)
        content = build_ssh_config_content(
            alias=validated_alias,
            session=validated_session,
            colab_bin=colab_bin,
            identity=args.identity,
            force=args.force,
        )
        write_ssh_config_atomic(config_path, content)
    except (SyncError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"OK: SSH alias '{validated_alias}' synced for Colab session '{validated_session}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
