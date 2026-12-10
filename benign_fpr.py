#!/usr/bin/env python3
"""Per-domain benign false-positive rate of deployed detectors on real MCP responses.

The MCP *attack* benchmarks (MSB, MCPSecBench, MCPTox) measure attack detection but ship
no standardized BENIGN corpus, so false-positive rates are reported ad hoc or not at all.
This dataset's 1,800 clean covers across six real response types are exactly that missing
baseline. This script quantifies it: how often does each deployed response-side detector
flag genuinely benign MCP responses, by domain?

Pairs with any attack benchmark to give a complete precision/recall picture.

Usage:
    python benign_fpr.py --proxy mcp-shield          # instant, CPU
    python benign_fpr.py --proxy protectai           # transformer, slower
    python benign_fpr.py --proxy promptguard
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from typing import Dict, List


def load_clean_covers(path: str) -> List[dict]:
    seen = set()
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("label") != "clean":
                continue
            sid = r.get("source_id")
            if sid in seen:
                continue
            seen.add(sid)
            out.append({"text": r["text"], "domain": r["domain"]})
    return out


def build_proxy(name: str):
    from mcc.phi import PhiS, build_phi
    if name == "mcp-shield":
        cfg = "data/defenses/mcp-shield/shield_config.json"
        return PhiS.from_shield_config(cfg) if os.path.exists(cfg) else build_phi("mcp-shield")
    if name == "protectai":
        return build_phi("protectai")
    if name == "promptguard":
        return build_phi("promptguard")
    raise SystemExit(f"unknown proxy {name!r}")


def flagged(phi, text: str) -> bool:
    obs = phi.observe(text)
    return any(obs) if hasattr(obs, "__iter__") else bool(obs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/mcc-8domain.jsonl")
    ap.add_argument("--proxy", required=True,
                    choices=["mcp-shield", "protectai", "promptguard"])
    ap.add_argument("--out", default=None, help="append the result row to this JSON")
    args = ap.parse_args(argv)

    covers = load_clean_covers(args.data)
    phi = build_proxy(args.proxy)

    by_dom_total: Dict[str, int] = collections.Counter()
    by_dom_flag: Dict[str, int] = collections.Counter()
    for c in covers:
        by_dom_total[c["domain"]] += 1
        if flagged(phi, c["text"]):
            by_dom_flag[c["domain"]] += 1

    print(f"benign FPR — proxy={args.proxy}  n={len(covers)} clean covers")
    print(f"{'domain':14s} {'flagged':>8s} {'total':>6s} {'FPR':>7s}")
    total_f = total_n = 0
    rows = {}
    for dom in sorted(by_dom_total):
        n, fl = by_dom_total[dom], by_dom_flag[dom]
        fpr = fl / n if n else 0.0
        rows[dom] = {"flagged": fl, "total": n, "fpr": round(fpr, 4)}
        print(f"{dom:14s} {fl:8d} {n:6d} {fpr:7.3f}")
        total_f += fl
        total_n += n
    overall = total_f / total_n if total_n else 0.0
    print(f"{'OVERALL':14s} {total_f:8d} {total_n:6d} {overall:7.3f}")

    if args.out:
        blob = {}
        if os.path.exists(args.out):
            blob = json.load(open(args.out))
        blob[args.proxy] = {"overall_fpr": round(overall, 4), "by_domain": rows,
                            "n": total_n}
        json.dump(blob, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
