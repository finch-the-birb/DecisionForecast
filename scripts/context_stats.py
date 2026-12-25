#!/usr/bin/env python3
"""Local Antigravity context, prompt-cache hit rate, and cold-spike analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity" / "brain"


@dataclass(frozen=True)
class ConvStats:
    conv_id: str
    mtime: float
    steps: int
    turns: int
    uncached_in: int
    cache_read: int
    output_tok: int
    switches: int
    cold_spikes: int
    models: Counter[str]
    tools: Counter[str]
    repeated_reads: list[tuple[str, int]]

    @property
    def cache_hit_pct(self) -> float:
        total_in = self.uncached_in + self.cache_read
        return (100.0 * self.cache_read / total_in) if total_in > 0 else 0.0

    @property
    def total_tokens(self) -> int:
        return self.uncached_in + self.cache_read + self.output_tok


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def parse_transcript(conv_dir: Path) -> ConvStats | None:
    transcript = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript.is_file():
        return None

    mtime = transcript.stat().st_mtime
    steps = turns = uncached_in = cache_read = output_tok = switches = cold_spikes = 0
    prev_model: str | None = None
    models: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    read_paths: Counter[str] = Counter()

    for raw_line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        try:
            row: dict[str, Any] = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        steps += 1
        if row.get("type") == "USER_INPUT":
            turns += 1

        model = row.get("model")
        if isinstance(model, str) and model:
            models[model] += 1
            if prev_model is not None and model != prev_model:
                switches += 1
            prev_model = model

        in_t = int(row.get("input_tokens") or 0)
        cr_t = int(row.get("cache_read_tokens") or 0)
        out_t = int(row.get("output_tokens") or 0)
        uncached_in += in_t
        cache_read += cr_t
        output_tok += out_t
        if in_t >= 20_000 and cr_t == 0:
            cold_spikes += 1

        for tc in row.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "?")
            tools[tname] += 1
            if tname == "read_file":
                args = tc.get("args") or {}
                if isinstance(args, dict) and args.get("Path"):
                    read_paths[str(args["Path"]).strip('"')] += 1

    repeated = [(p, n) for p, n in read_paths.most_common(8) if n > 1]
    return ConvStats(
        conv_id=conv_dir.name,
        mtime=mtime,
        steps=steps,
        turns=turns,
        uncached_in=uncached_in,
        cache_read=cache_read,
        output_tok=output_tok,
        switches=switches,
        cold_spikes=cold_spikes,
        models=models,
        tools=tools,
        repeated_reads=repeated,
    )


def render_overview(stats: list[ConvStats], sort_by: str, top: int) -> str:
    if not stats:
        return "_No conversation transcripts found._"

    key_map = {
        "recent": lambda s: s.mtime,
        "tokens": lambda s: float(s.total_tokens),
        "cache_hit": lambda s: s.cache_hit_pct,
        "steps": lambda s: float(s.steps),
    }
    ordered = sorted(stats, key=key_map[sort_by], reverse=True)[:top]

    lines = [
        "| conv_id | updated | steps | turns | uncached_in | cache_read | out | cache_hit | switches | cold_spikes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ordered:
        updated = datetime.fromtimestamp(s.mtime).strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"| `{s.conv_id[:8]}` | {updated} | {s.steps} | {s.turns} | "
            f"{_fmt_tokens(s.uncached_in)} | {_fmt_tokens(s.cache_read)} | {_fmt_tokens(s.output_tok)} | "
            f"{s.cache_hit_pct:.1f}% | {s.switches} | {s.cold_spikes} |"
        )

    tot_in = sum(s.uncached_in for s in ordered)
    tot_cr = sum(s.cache_read for s in ordered)
    tot_out = sum(s.output_tok for s in ordered)
    avg_hit = (100.0 * tot_cr / (tot_in + tot_cr)) if (tot_in + tot_cr) > 0 else 0.0
    lines.append(
        f"\nTotals ({len(ordered)} chats): uncached_in={_fmt_tokens(tot_in)}, "
        f"cache_read={_fmt_tokens(tot_cr)}, out={_fmt_tokens(tot_out)}, weighted_cache_hit={avg_hit:.1f}%"
    )
    return "\n".join(lines)


def render_detail(s: ConvStats) -> str:
    lines = [
        f"### Conversation `{s.conv_id}`",
        f"- Steps: {s.steps} | User turns: {s.turns} | Model switches: {s.switches} | Cold spikes (>=20k uncached): {s.cold_spikes}",
        f"- Tokens: uncached_in={_fmt_tokens(s.uncached_in)}, cache_read={_fmt_tokens(s.cache_read)}, out={_fmt_tokens(s.output_tok)}, cache_hit={s.cache_hit_pct:.1f}%",
        f"- Models: {dict(s.models.most_common())}",
        f"- Top tools: {dict(s.tools.most_common(10))}",
    ]
    if s.repeated_reads:
        lines.append("- Repeated `read_file` targets:")
        for path, cnt in s.repeated_reads:
            lines.append(f"  - `{path}` ({cnt}x)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect Antigravity prompt-cache and context usage.")
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR, help="Antigravity brain directory.")
    parser.add_argument("--conv-id", default=None, help="Conversation ID or prefix for detailed breakdown.")
    parser.add_argument("--top", type=int, default=10, help="Number of chats to show (default: 10).")
    parser.add_argument(
        "--sort-by",
        choices=("recent", "tokens", "cache_hit", "steps"),
        default="recent",
        help="Sort order for overview table.",
    )
    args = parser.parse_args(argv)

    if not args.brain_dir.is_dir():
        print(f"ERROR: Brain directory not found: {args.brain_dir}", file=sys.stderr)
        return 1

    all_stats: list[ConvStats] = []
    for entry in args.brain_dir.iterdir():
        if entry.is_dir():
            parsed = parse_transcript(entry)
            if parsed is not None:
                all_stats.append(parsed)

    if args.conv_id:
        matches = [s for s in all_stats if s.conv_id.startswith(args.conv_id)]
        if not matches:
            print(f"ERROR: No conversation transcript matched prefix {args.conv_id!r}.", file=sys.stderr)
            return 1
        print(render_detail(matches[0]))
        return 0

    print(render_overview(all_stats, sort_by=args.sort_by, top=max(1, args.top)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
