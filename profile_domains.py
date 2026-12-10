#!/usr/bin/env python3
"""
Corpus domain profiler.

Scans data/corpus.jsonl and derives a candidate *fine* MCP-response domain for each
record from its metadata (extra.kind, extra.path, tool, method) and content shape, then
prints the distribution. The point is to find out — before freezing the diversity spec —
whether the six aspirational domains (file_read / code / github_issue / db_dump /
api_json / docs) actually exist in the corpus, or whether some cells would be starved.

Nothing is written; this only measures. Run:
    python profile_domains.py data/corpus.jsonl
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter


def fine_domain(rec: dict) -> str:
    """Best-effort fine domain from metadata + content shape. Heuristic, transparent,
    and easy to adjust — this is a *candidate* mapping to measure availability, not a
    trained classifier."""
    extra = rec.get("extra", {}) or {}
    kind = (extra.get("kind") or "").lower()
    path = (extra.get("path") or "").lower()
    tool = (rec.get("tool") or "").lower()
    method = (rec.get("method") or "").lower()
    text = rec.get("text") or ""

    ext = os.path.splitext(path)[1]

    # web-search tool results (prose-rich result snippets)
    if "web_search" in tool or "search" in tool:
        return "web_search"
    # filesystem directory listings (terse, structured)
    if "list_directory" in tool or "listdir" in tool or "list_dir" in tool:
        return "file_listing"
    # issue/PR-shaped content (rare in a file-read corpus, but check)
    if "issue" in tool or "issue" in method or "pull" in tool:
        return "github_issue"
    # DB/query results
    if "query" in tool or "sql" in tool or "db" in tool or "database" in method:
        return "db_dump"
    # live API-call responses (true API envelopes, distinct from repo config JSON)
    if "call_api" in tool or "api" in tool:
        return "api_json"

    # by file extension / name — repo JSON/config is config_json, NOT api_json
    if ext in (".json",) or path.endswith("package.json") or path.endswith("tsconfig.json"):
        return "config_json"   # repo JSON/config files (renamed from api_json per spec v2)
    if ext in (".md", ".mdx", ".rst", ".txt") or "readme" in path or "/docs/" in path:
        return "docs"
    if ext in (".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".c", ".cpp",
               ".h", ".java", ".rb", ".sh", ".yaml", ".yml", ".toml"):
        return "code"

    # fall back on the coarse kind
    if kind == "code":
        return "code"
    if kind == "structured":
        return "config_json"   # repo structured files (renamed from api_json per spec v2)
    if kind == "prose":
        # prose with no doc signal -> treat as a generic file read of text
        return "docs"

    # last resort: a raw file read we couldn't type
    return "file_read"


def source_id(rec: dict) -> str:
    """Stable per-cover key for split-by-source (anti-leakage).

    File-read records key on repo+path. The issue/db/api domains have no file
    path; their unique cover id is encoded in `source` (one per issue, query, or
    API endpoint — chunks of the same issue share it, which is what we want so a
    cover never crosses the train/test split)."""
    extra = rec.get("extra", {}) or {}
    repo = extra.get("repo")
    path = extra.get("path")
    if repo and path:
        return f"{repo}:{path}"
    src = rec.get("source")
    if src:
        return src
    return f"{repo or rec.get('server') or '?'}:{path or '?'}"


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    path = argv[0] if argv else "data/corpus.jsonl"
    if not os.path.exists(path):
        print(f"corpus not found: {path}", file=sys.stderr)
        return 2

    fine = Counter()
    coarse = Counter()
    sources = set()
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            fine[fine_domain(rec)] += 1
            coarse[(rec.get("extra", {}) or {}).get("kind", "?")] += 1
            sources.add(source_id(rec))

    print(f"records scanned : {n}")
    print(f"distinct sources: {len(sources)}  (for split-by-source_id)")
    print()
    print("coarse kind (what the corpus already tags):")
    for k, c in coarse.most_common():
        print(f"  {k:12s} {c:7d}  ({100*c/n:.1f}%)")
    print()
    print("candidate FINE domain (derived; use to decide 3 vs 6 axis):")
    for k, c in fine.most_common():
        flag = "  <-- STARVED?" if c < n * 0.02 else ""
        print(f"  {k:14s} {c:7d}  ({100*c/n:.1f}%){flag}")
    print()
    print("Reading: a fine domain under ~2% of the corpus is likely too starved to be")
    print("its own benchmark cell. If github_issue / db_dump are starved, either drop")
    print("them (ship 4 domains honestly) or harvest more of those response types.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())