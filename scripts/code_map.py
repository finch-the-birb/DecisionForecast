#!/usr/bin/env python3
"""Zero-dependency AST symbol map and internal import graph for Python modules."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

SKIP_DIRS = {"__pycache__", ".venv", "venv", ".git", ".mypy_cache", ".ruff_cache", ".pytest_cache"}


def _collect_py_files(targets: list[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if target.is_file() and target.suffix == ".py":
            resolved = target.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(target)
        elif target.is_dir():
            for path in sorted(target.rglob("*.py")):
                if any(part in SKIP_DIRS for part in path.parts):
                    continue
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(path)
    return files


def _fmt_args(args: ast.arguments) -> str:
    names = [a.arg for a in args.posonlyargs]
    names.extend(a.arg for a in args.args)
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    if len(names) > 6:
        return ", ".join(names[:5]) + f", ... (+{len(names) - 5})"
    return ", ".join(names)


def _extract_internal_imports(tree: ast.AST) -> list[str]:
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("src.", "scripts.")):
                    deps.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("src.", "scripts.")):
            deps.add(node.module)
    return sorted(deps)


def inspect_file(path: Path) -> tuple[list[str], list[str]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except SyntaxError as exc:
        return [], [f"  (SyntaxError at line {exc.lineno})"]

    imports = _extract_internal_imports(tree)
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end = node.end_lineno or node.lineno
            symbols.append(f"  class {node.name} (L{node.lineno}-L{end})")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    mend = item.end_lineno or item.lineno
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    symbols.append(
                        f"    {prefix} {item.name}({_fmt_args(item.args)}) (L{item.lineno}-L{mend})"
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = node.end_lineno or node.lineno
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            symbols.append(
                f"  {prefix} {node.name}({_fmt_args(node.args)}) (L{node.lineno}-L{end})"
            )
    return imports, symbols


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print internal import graph and AST symbol map with line ranges."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Python files or directories to map (e.g. src/stage2/ scripts/run_stage2_socp.py).",
    )
    parser.add_argument("--no-imports", action="store_true", help="Omit the internal import graph.")
    args = parser.parse_args(argv)

    files = _collect_py_files(args.paths)
    if not files:
        print("ERROR: No Python files found.", file=sys.stderr)
        return 1

    import_edges: list[tuple[Path, list[str]]] = []
    symbol_blocks: list[str] = []

    for path in files:
        imports, symbols = inspect_file(path)
        if imports:
            import_edges.append((path, imports))
        line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        header = f"{path.as_posix()} ({line_count} lines)"
        if symbols:
            symbol_blocks.append("\n".join([header, *symbols]))
        else:
            symbol_blocks.append(f"{header}\n  (no top-level classes/functions)")

    if not args.no_imports and import_edges:
        print("## Internal Import Graph")
        for path, deps in import_edges:
            print(f"- {path.as_posix()} -> {', '.join(deps)}")
        print()

    print("## Symbol Map")
    print("\n".join(symbol_blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
