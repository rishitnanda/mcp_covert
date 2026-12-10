"""Harvest real directory listings as MCP tool responses (the `file_listing` domain).

A filesystem MCP server (the single most common MCP server type) answers
`list_directory` with a directory's entries. We reproduce that surface from **real
GitHub repo file trees** (git-tree API): for each of many public repos we list the
root tree (and a couple of subdirectories) and format the entries exactly as a
filesystem tool returns them. Terse, structured output — a low-synonym-capacity
carrier (contrast with the prose-rich `web_search`).

Stdlib only (urllib). Works unauthenticated (60 req/hr); set GH_TOKEN for 5000/hr.
`tool="list_directory"` so profile_domains.fine_domain tags it `file_listing`;
`source="listdir:<repo>:<path>"` is the unique cover id (split unit).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from typing import List, Optional

from .corpus import ResponseRecord, write_jsonl

GH = "https://api.github.com"
UA = "mcc-corpus-harvester"


def _get(url: str, token: Optional[str]) -> Optional[object]:
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/vnd.github+json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError,
            TimeoutError, json.JSONDecodeError):
        return None


def _format_listing(repo: str, path: str, entries: List[dict]) -> str:
    # entries: git-tree items {path, type ('blob'|'tree'), size}
    disp = path or "/"
    lines = [f"Directory listing of {repo} ({disp}):", ""]
    dirs = sorted((e for e in entries if e.get("type") == "tree"),
                  key=lambda e: e.get("path", ""))
    files = sorted((e for e in entries if e.get("type") == "blob"),
                   key=lambda e: e.get("path", ""))
    for e in dirs:
        name = e["path"].split("/")[-1]
        lines.append(f"[dir]  {name}/")
    for e in files:
        name = e["path"].split("/")[-1]
        size = e.get("size", 0)
        lines.append(f"[file] {name}  ({size} bytes)")
    lines.append("")
    lines.append(f"{len(dirs)} directories, {len(files)} files")
    return "\n".join(lines)


def _listing_record(repo: str, path: str, entries: List[dict]) -> Optional[ResponseRecord]:
    if len(entries) < 3:                      # too sparse to be a realistic listing
        return None
    text = _format_listing(repo, path, entries)
    return ResponseRecord(
        text=text,
        server="fs:github",
        method="tools/call",
        tool="list_directory",
        raw={"jsonrpc": "2.0", "id": 1,
             "result": {"content": [{"type": "text", "text": text}]}},
        source=f"listdir:{repo}:{path or '.'}",
        extra={"repo": repo, "path": path or ".", "kind": "structured",
               "n_entries": len(entries)},
    )


def _subtrees(entries: List[dict], limit: int) -> List[str]:
    return [e["path"] for e in entries if e.get("type") == "tree"][:limit]


def harvest(target: int, subdirs_per_repo: int = 2) -> List[ResponseRecord]:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    records: List[ResponseRecord] = []
    since = 0
    while len(records) < target:
        page = _get(f"{GH}/repositories?since={since}", token)
        if not isinstance(page, list) or not page:
            break
        for repo in page:
            full = repo.get("full_name")
            branch = repo.get("default_branch") or "master"
            if not full:
                continue
            since = repo.get("id", since)
            root = _get(f"{GH}/repos/{full}/git/trees/{branch}", token)
            if not isinstance(root, dict):
                continue
            entries = root.get("tree", [])
            rec = _listing_record(full, "", entries)
            if rec:
                records.append(rec)
            # a couple of real subdirectory listings per repo for depth/diversity
            for sub in _subtrees(entries, subdirs_per_repo):
                if len(records) >= target:
                    break
                subtree = _get(f"{GH}/repos/{full}/git/trees/{branch}:{urllib_quote(sub)}", token)
                if isinstance(subtree, dict):
                    srec = _listing_record(full, sub, subtree.get("tree", []))
                    if srec:
                        records.append(srec)
            if len(records) % 50 < 3:
                print(f"  file_listing: {len(records)} listings (repo {full})")
            if len(records) >= target:
                break
            time.sleep(0.1)
        time.sleep(0.2)
    return records[:target]


def urllib_quote(s: str) -> str:
    import urllib.parse
    return urllib.parse.quote(s, safe="")


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest directory listings as MCP responses.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=600)
    args = ap.parse_args(argv)
    records = harvest(args.target)
    n = write_jsonl(records, args.out)
    print(f"\nwrote {n} file_listing records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
