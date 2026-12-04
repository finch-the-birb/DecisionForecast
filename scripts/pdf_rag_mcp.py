#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "mcp>=1.0.0",
#     "pymupdf>=1.24.0",
# ]
# ///
"""Lightweight local PDF RAG MCP server backed by PyMuPDF and SQLite FTS5."""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from pathlib import Path

import pymupdf

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAPERS_DIR = REPO_ROOT / "Articles"
DEFAULT_DB_PATH = REPO_ROOT / ".cache" / "papers_fts.db"

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150
MAX_SEARCH_CHARS = 6000  # ~1500 tokens at ~4 chars/token
MAX_PAGE_CHARS = 12000
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

mcp = MCPServer("pdf-rag")


def _resolve_paths(
    papers_dir: Path | None = None,
    db_path: Path | None = None,
) -> tuple[Path, Path]:
    resolved_papers = papers_dir or Path(
        os.environ.get("PDF_RAG_PAPERS_DIR", str(DEFAULT_PAPERS_DIR))
    )
    resolved_db = db_path or Path(
        os.environ.get("PDF_RAG_DB_PATH", str(DEFAULT_DB_PATH))
    )
    return resolved_papers.resolve(), resolved_db.resolve()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS papers (
            filename TEXT PRIMARY KEY,
            page_count INTEGER NOT NULL,
            mtime REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pages (
            filename TEXT NOT NULL,
            page INTEGER NOT NULL,
            content TEXT NOT NULL,
            PRIMARY KEY (filename, page)
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            filename,
            page UNINDEXED,
            chunk_idx UNINDEXED,
            content,
            tokenize='porter unicode61'
        );
        """
    )


def _chunk_text(text: str, chunk_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_chars:
        return [normalized]

    chunks: list[str] = []
    step = max(1, chunk_chars - overlap)
    start = 0
    while start < len(normalized):
        end = start + chunk_chars
        chunks.append(normalized[start:end].strip())
        if end >= len(normalized):
            break
        start += step
    return chunks


def build_index(papers_dir: Path, db_path: Path, force: bool = False) -> int:
    """Parse PDF files under papers_dir and populate the SQLite FTS5 index."""
    if force and db_path.exists():
        db_path.unlink()

    with _connect(db_path) as conn:
        _init_schema(conn)
        if not force:
            count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            if count > 0:
                return int(count)

        if not papers_dir.exists():
            print(f"[pdf-rag] Papers directory not found: {papers_dir}", file=sys.stderr)
            return 0

        pdf_files = sorted(papers_dir.rglob("*.pdf"))
        conn.execute("DELETE FROM papers")
        conn.execute("DELETE FROM pages")
        conn.execute("DELETE FROM chunks_fts")

        indexed = 0
        for pdf_path in pdf_files:
            rel_name = pdf_path.relative_to(papers_dir).as_posix()
            try:
                doc = pymupdf.open(pdf_path)
            except (pymupdf.FileDataError, OSError, RuntimeError) as exc:
                print(f"[pdf-rag] Skipping unreadable PDF {rel_name}: {exc}", file=sys.stderr)
                continue

            try:
                page_count = len(doc)
                mtime = pdf_path.stat().st_mtime
                conn.execute(
                    "INSERT INTO papers (filename, page_count, mtime) VALUES (?, ?, ?)",
                    (rel_name, page_count, mtime),
                )
                for page_idx in range(page_count):
                    page_num = page_idx + 1
                    page_text = doc[page_idx].get_text("text") or ""
                    conn.execute(
                        "INSERT INTO pages (filename, page, content) VALUES (?, ?, ?)",
                        (rel_name, page_num, page_text),
                    )
                    for chunk_idx, chunk in enumerate(_chunk_text(page_text)):
                        conn.execute(
                            "INSERT INTO chunks_fts (filename, page, chunk_idx, content) "
                            "VALUES (?, ?, ?, ?)",
                            (rel_name, page_num, chunk_idx, chunk),
                        )
                indexed += 1
            finally:
                doc.close()

        conn.commit()
        print(f"[pdf-rag] Indexed {indexed} PDF(s) into {db_path}", file=sys.stderr)
        return indexed


def _ensure_index() -> Path:
    papers_dir, db_path = _resolve_paths()
    if not db_path.exists():
        build_index(papers_dir, db_path, force=False)
    else:
        with _connect(db_path) as conn:
            _init_schema(conn)
            count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        if count == 0:
            build_index(papers_dir, db_path, force=False)
    return db_path


def _sanitize_fts_query(query: str) -> str:
    tokens = TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " AND ".join(f'"{tok}"' for tok in tokens[:12])


@mcp.tool()
def list_papers() -> str:
    """List all indexed PDF files and their page counts."""
    db_path = _ensure_index()
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT filename, page_count FROM papers ORDER BY filename ASC"
        ).fetchall()
    if not rows:
        return "No PDF papers indexed. Check PDF_RAG_PAPERS_DIR or run with --reindex."

    lines = [f"- {row['filename']} ({row['page_count']} pages)" for row in rows]
    header = f"Indexed papers ({len(rows)} total):"
    output = "\n".join([header, *lines])
    if len(output) > MAX_SEARCH_CHARS:
        return output[: MAX_SEARCH_CHARS - 24] + "\n... [list truncated]"
    return output


@mcp.tool()
def search_papers(query: str, top_k: int = 5, filename: str | None = None) -> str:
    """Search indexed PDF chunks with SQLite FTS5 (BM25), capped at ~1500 tokens.

    Optionally restrict results to a specific paper via `filename` (exact or substring).
    """
    db_path = _ensure_index()
    fts_query = _sanitize_fts_query(query)
    if not fts_query:
        return "Query produced no searchable terms."

    limit = max(1, min(int(top_k), 15))
    with _connect(db_path) as conn:
        matched_files: list[str] | None = None
        if filename is not None and filename.strip():
            target = filename.strip()
            exact = conn.execute(
                "SELECT filename FROM papers WHERE filename = ?",
                (target,),
            ).fetchall()
            if exact:
                matched_files = [str(r["filename"]) for r in exact]
            else:
                partial = conn.execute(
                    "SELECT filename FROM papers WHERE lower(filename) LIKE ?",
                    (f"%{target.lower()}%",),
                ).fetchall()
                if not partial:
                    return f"No indexed paper matches filename={filename!r}. Call list_papers() first."
                matched_files = [str(r["filename"]) for r in partial]

        def _run_fts(expr: str) -> list[sqlite3.Row]:
            if matched_files is None:
                return conn.execute(
                    """
                    SELECT filename, page, content, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (expr, limit),
                ).fetchall()
            placeholders = ",".join("?" for _ in matched_files)
            return conn.execute(
                f"""
                SELECT filename, page, content, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ? AND filename IN ({placeholders})
                ORDER BY rank ASC
                LIMIT ?
                """,
                (expr, *matched_files, limit),
            ).fetchall()

        rows = _run_fts(fts_query)
        if not rows and " AND " in fts_query:
            rows = _run_fts(fts_query.replace(" AND ", " OR "))

    if not rows:
        scope = f" in {filename!r}" if filename else ""
        return f"No matches found for query: {query!r}{scope}"

    sections: list[str] = []
    used_chars = 0
    for row in rows:
        block = f"[{row['filename']} | page {row['page']}]\n{row['content']}\n"
        remaining = MAX_SEARCH_CHARS - used_chars
        if remaining <= 80:
            break
        if len(block) > remaining:
            sections.append(block[: remaining - 18] + "\n... [truncated]")
            used_chars = MAX_SEARCH_CHARS
            break
        sections.append(block)
        used_chars += len(block) + 1

    return "\n".join(sections).strip()


@mcp.tool()
def read_paper_page(filename: str, page: int) -> str:
    """Return the full extracted text of a specific PDF page (1-based)."""
    if page < 1:
        return f"Invalid page number {page}: pages are 1-based."

    db_path = _ensure_index()
    with _connect(db_path) as conn:
        paper = conn.execute(
            "SELECT filename, page_count FROM papers WHERE filename = ?",
            (filename,),
        ).fetchone()

        if paper is None:
            matches = conn.execute(
                "SELECT filename, page_count FROM papers WHERE filename LIKE ?",
                (f"%/{filename}",),
            ).fetchall()
            if len(matches) == 1:
                paper = matches[0]
            elif len(matches) > 1:
                candidates = ", ".join(m["filename"] for m in matches[:10])
                return f"Ambiguous filename {filename!r}. Matches: {candidates}"
            else:
                return f"Paper not found in index: {filename!r}. Call list_papers() first."

        resolved_name = str(paper["filename"])
        total_pages = int(paper["page_count"])
        if page > total_pages:
            return f"Page {page} out of range for {resolved_name} (1..{total_pages})."

        row = conn.execute(
            "SELECT content FROM pages WHERE filename = ? AND page = ?",
            (resolved_name, page),
        ).fetchone()

    text = (row["content"] if row else "").strip()
    if not text:
        text = "[No extractable text on this page]"
    header = f"[{resolved_name} | page {page} / {total_pages}]\n"
    if len(header) + len(text) > MAX_PAGE_CHARS:
        allowed = MAX_PAGE_CHARS - len(header) - 24
        text = text[:allowed] + "\n... [page truncated]"
    return header + text


def main() -> None:
    parser = argparse.ArgumentParser(description="Local PDF RAG MCP server (SQLite FTS5)")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force full rebuild of the SQLite FTS5 index and exit.",
    )
    parser.add_argument(
        "--papers-dir",
        type=Path,
        default=None,
        help="Override directory containing PDF papers (default: <repo>/Articles).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Override SQLite FTS5 database path (default: <repo>/.cache/papers_fts.db).",
    )
    args = parser.parse_args()

    papers_dir, db_path = _resolve_paths(args.papers_dir, args.db_path)
    os.environ["PDF_RAG_PAPERS_DIR"] = str(papers_dir)
    os.environ["PDF_RAG_DB_PATH"] = str(db_path)

    if args.reindex:
        build_index(papers_dir, db_path, force=True)
        return

    _ensure_index()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
