"""Harvest real web-search results as MCP tool responses (the `web_search` domain).

A web-search MCP server (Brave, Tavily, etc.) returns a ranked list of result
snippets as v(rho). We reproduce that surface from the **Hacker News Algolia search
API** (free, no auth, built for high-volume app use — no aggressive throttling): for
each of many distinct query terms we fetch the top story hits and format them exactly
as a search tool returns them to the model (title, URL, snippet, metadata). Prose-rich,
so this is a high-synonym-capacity carrier (contrast with the terse `file_listing`).

Query terms are distinct words from the system dictionary (real English words →
real result pages), with an embedded fallback list. Stream-writes each record and
resumes, so a timeout never loses progress.

Stdlib only (urllib). `tool="web_search"` so profile_domains.fine_domain tags it
`web_search`; `source="websearch:<query>"` is the unique cover id (split unit).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

from .corpus import ResponseRecord

ALGOLIA = "http://hn.algolia.com/api/v1/search"
UA = "mcc-corpus-harvester (research)"
_FALLBACK_TERMS = (
    "database compiler kernel encryption network protocol latency cache queue "
    "scheduler container runtime browser renderer parser garbage memory thread "
    "payment ledger blockchain registry pipeline deployment firmware sensor robot "
    "neural transformer embedding gradient inference quantum photonics battery "
    "antenna satellite telescope genome protein vaccine climate reactor turbine "
    "privacy surveillance censorship moderation copyright patent startup funding "
    "spreadsheet terminal keyboard display processor silicon lithography"
).split()


def _get(url: str, retries: int = 3) -> Optional[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(2 + attempt)
                continue
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(1 + attempt)
            continue
    return None


def _query_terms() -> List[str]:
    path = "/usr/share/dict/words"
    terms: List[str] = []
    if os.path.exists(path):
        for w in open(path, encoding="utf-8", errors="ignore"):
            w = w.strip().lower()
            if w.isalpha() and 4 <= len(w) <= 12:
                terms.append(w)
    terms = sorted(set(terms)) or list(_FALLBACK_TERMS)
    random.Random(0).shuffle(terms)
    return terms


def _search(query: str, limit: int = 8) -> Optional[ResponseRecord]:
    url = f"{ALGOLIA}?{urllib.parse.urlencode({'query': query, 'tags': 'story', 'hitsPerPage': limit})}"
    data = _get(url)
    if not data:
        return None
    hits = [h for h in data.get("hits", []) if h.get("title")]
    if len(hits) < 3:
        return None
    lines = [f'Search results for "{query}" ({data.get("nbHits", len(hits))} matches):', ""]
    for i, h in enumerate(hits, 1):
        title = h.get("title", "").strip()
        link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
        snippet = (h.get("story_text") or "").strip().replace("\n", " ")
        meta = f"{h.get('points', 0)} points, {h.get('num_comments', 0)} comments, by {h.get('author', '?')}"
        lines.append(f"{i}. {title}")
        lines.append(f"   {link}")
        if snippet:
            lines.append(f"   {snippet[:240]}")
        lines.append(f"   ({meta})")
        lines.append("")
    text = "\n".join(lines).strip()
    return ResponseRecord(
        text=text,
        server="search:hn-algolia",
        method="tools/call",
        tool="web_search",
        raw={"jsonrpc": "2.0", "id": 1,
             "result": {"content": [{"type": "text", "text": text}]}},
        source=f"websearch:{query}",
        extra={"query": query, "kind": "prose", "n_results": len(hits)},
    )


def harvest_stream(target: int, out_path: str) -> int:
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(l).get("extra", {}).get("query"))
            except Exception:
                pass
    n = len(done)
    print(f"  resuming with {n} already harvested")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fh = open(out_path, "a", encoding="utf-8")
    for q in _query_terms():
        if n >= target:
            break
        if q in done:
            continue
        rec = _search(q)
        done.add(q)
        if rec:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            if n % 50 == 0:
                print(f"  web_search: {n} result pages")
        time.sleep(0.12)
    fh.close()
    return n


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest web-search results as MCP responses.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=600)
    args = ap.parse_args(argv)
    n = harvest_stream(args.target, args.out)
    print(f"\nwrote {n} web_search records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
