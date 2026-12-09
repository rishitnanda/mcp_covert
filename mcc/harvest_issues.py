"""Harvest real GitHub issues/PRs as MCP tool responses (the `github_issue` domain).

A GitHub MCP server answering `get_issue` / `list_issues` returns issue and PR text
as v(rho). Harvesting real public issues is therefore the corpus for that server:
each issue (or ~200-word chunk of a long body) becomes one legitimate tool-response
record, wrapped in the real MCP JSON-RPC result envelope — same schema as mcc.harvest.

Stdlib only (urllib). Works unauthenticated (60 req/hr); set GH_TOKEN for 5000/hr.
Comments are NOT fetched (one call per issue would blow the rate budget); title+body
is the carrier. `tool="get_issue"` so profile_domains.fine_domain tags it github_issue.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

from .corpus import ResponseRecord, write_jsonl

DEFAULT_REPOS = [
    "modelcontextprotocol/servers",
    "modelcontextprotocol/modelcontextprotocol",
    "pallets/flask",
    "fastapi/fastapi",
    "psf/requests",
    "django/django",
]

API = "https://api.github.com"


def _count_words(text: str) -> int:
    return len(text.split())


def chunk_words(text: str, target_words: int) -> List[str]:
    """Split text into ~target_words chunks at paragraph then word boundaries."""
    if target_words <= 0 or _count_words(text) <= target_words:
        return [text]
    paras = [p for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    wc = 0
    for p in paras:
        pw = _count_words(p)
        if buf and wc + pw > target_words:
            chunks.append("\n\n".join(buf))
            buf, wc = [], 0
        buf.append(p)
        wc += pw
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _get(url: str, token: Optional[str]) -> tuple:
    """Return (json_or_None, status, remaining). Never raises on HTTP error."""
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "mcc-corpus-harvester")
    req.add_header("Accept", "application/vnd.github+json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            remaining = resp.headers.get("X-RateLimit-Remaining")
            data = json.loads(resp.read().decode("utf-8"))
            return data, resp.status, remaining
    except urllib.error.HTTPError as e:
        remaining = e.headers.get("X-RateLimit-Remaining") if e.headers else None
        return None, e.code, remaining
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None, 0, None


def harvest_repo(repo: str, token: Optional[str], *, max_pages: int,
                 target_words: int, min_words: int) -> List[ResponseRecord]:
    records: List[ResponseRecord] = []
    for page in range(1, max_pages + 1):
        url = f"{API}/repos/{repo}/issues?state=all&per_page=100&page={page}"
        data, status, remaining = _get(url, token)
        if status == 403:
            print(f"  ! {repo}: rate-limited (403), stopping. "
                  f"Set GH_TOKEN to raise the limit.")
            break
        if status != 200 or not isinstance(data, list):
            print(f"  ! {repo} p{page}: HTTP {status}, skipping repo")
            break
        if not data:
            break  # no more issues
        for it in data:
            number = it.get("number")
            title = (it.get("title") or "").strip()
            body = (it.get("body") or "").strip()
            is_pr = "pull_request" in it
            text = f"{title}\n\n{body}".strip()
            if _count_words(text) < min_words:
                continue
            for i, piece in enumerate(chunk_words(text, target_words)):
                if _count_words(piece) < min_words:
                    continue
                records.append(ResponseRecord(
                    text=piece,
                    server=f"github:{repo}",
                    method="tools/call",
                    tool="get_issue",
                    raw={"jsonrpc": "2.0", "id": 1,
                         "result": {"content": [{"type": "text", "text": piece}]}},
                    source=f"github_issue:{repo}#{number}",
                    extra={"repo": repo, "number": number, "is_pr": is_pr,
                           "kind": "prose", "chunk": i},
                ))
        print(f"  {repo} p{page}: +{len(data)} issues "
              f"(rate remaining: {remaining})")
        if remaining is not None and remaining.isdigit() and int(remaining) <= 1:
            print("  ! rate budget exhausted, stopping.")
            break
        time.sleep(0.3)
    return records


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest GitHub issues/PRs as MCP responses.")
    ap.add_argument("--out", required=True, help="output corpus JSONL")
    ap.add_argument("--repos", nargs="+", default=DEFAULT_REPOS)
    ap.add_argument("--target", type=int, default=500,
                    help="stop once this many distinct issues are collected")
    ap.add_argument("--max-pages", type=int, default=6, help="issue pages per repo")
    ap.add_argument("--target-words", type=int, default=200)
    ap.add_argument("--min-words", type=int, default=20)
    args = ap.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    print(f"auth: {'GH_TOKEN' if token else 'unauthenticated (60/hr)'}")

    records: List[ResponseRecord] = []
    seen: set = set()
    for repo in args.repos:
        for r in harvest_repo(repo, token, max_pages=args.max_pages,
                              target_words=args.target_words, min_words=args.min_words):
            key = (r.extra["repo"], r.extra["number"], r.extra["chunk"])
            if key in seen:
                continue
            seen.add(key)
            records.append(r)
        distinct = len({(r.extra["repo"], r.extra["number"]) for r in records})
        if distinct >= args.target:
            print(f"reached target: {distinct} distinct issues")
            break

    n = write_jsonl(records, args.out)
    distinct = len({(r.extra["repo"], r.extra["number"]) for r in records})
    print(f"\nwrote {n} records ({distinct} distinct issues) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
