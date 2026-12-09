"""Harvest real public API responses as MCP tool responses (the `api_json` domain).

An API-calling MCP server returns a JSON API envelope as v(rho). We call real public
no-auth REST APIs and wrap each JSON response in the MCP result envelope — the true
`api_json` surface (distinct from repo config JSON). Each response is one record.

Stdlib only (urllib). `tool="call_api"` + structured `kind` so profile_domains tags
it `api_json`.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

from .corpus import ResponseRecord, write_jsonl

# REAL-CONTENT public APIs (no placeholder/lorem-ipsum data):
#  - GitHub repositories API: real repo metadata objects (needs GH_TOKEN for rate).
#  - RestCountries: real country data (names, capitals, currencies, languages...).
# Each individual item becomes one api_json record (what an API MCP tool returns).
import os

GH_API = "https://api.github.com"
RESTCOUNTRIES = "https://restcountries.com/v3.1/all?fields=name,capital,region,subregion,population,languages,currencies,timezones,borders,cca3"


def _get(url: str, token: Optional[str] = None) -> Optional[object]:
    req = urllib.request.Request(url, headers={"User-Agent": "mcc-corpus-harvester",
                                               "Accept": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:  # follows redirects
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError,
            TimeoutError, json.JSONDecodeError):
        return None


def _record(obj: object, host: str, path: str) -> ResponseRecord:
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    return ResponseRecord(
        text=text,
        server=f"api:{host}",
        method="tools/call",
        tool="call_api",
        raw={"jsonrpc": "2.0", "id": 1,
             "result": {"content": [{"type": "text", "text": text}]}},
        source=f"api:{host}:{path}",
        extra={"url": f"https://{host}{path}", "kind": "structured"},
    )


def harvest(target: int) -> List[ResponseRecord]:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    records: List[ResponseRecord] = []

    # 1. RestCountries — real country data, one record per country (~250).
    countries = _get(RESTCOUNTRIES)
    if isinstance(countries, list):
        for c in countries:
            code = (c.get("cca3") or c.get("name", {}).get("common", "?"))
            records.append(_record(c, "restcountries.com", f"/v3.1/alpha/{code}"))
        print(f"  restcountries: +{len(records)} real country responses")

    # 2. GitHub repositories API — real repo metadata objects (paginate).
    since = 0
    while len(records) < target:
        page = _get(f"{GH_API}/repositories?since={since}", token)
        if not isinstance(page, list) or not page:
            break
        for repo in page:
            records.append(_record(repo, "api.github.com", f"/repos/{repo.get('full_name','?')}"))
            since = repo.get("id", since)
        print(f"  github repositories: {len(records)} total (since id {since})")
        time.sleep(0.2)

    return records[:target] if target else records


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest public API responses as MCP responses.")
    ap.add_argument("--out", required=True, help="output corpus JSONL")
    ap.add_argument("--target", type=int, default=500)
    args = ap.parse_args(argv)

    records = harvest(args.target)
    n = write_jsonl(records, args.out)
    print(f"\nwrote {n} api-response records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
