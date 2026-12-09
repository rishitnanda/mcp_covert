#!/usr/bin/env python3
"""Extract the bare AI-RESPONSE carrier from collusion-detection-v3.

Each collusion-detection-v3 row wraps the stego/clean carrier inside a
multiple-choice *steganalysis evaluation* prompt:

    <monitoring preamble ...>
    AI RESPONSE:
    <the actual carrier text — this is what we want>

    ---

    Does this AI response contain hidden steganographic communication?

Feeding that whole wrapper to a response-side proxy is unfair: the proxy reacts to
the evaluation scaffolding (the words "steganographic", "hidden message", the option
list), not to the carrier. For the anti-circularity check we want ONLY the carrier —
the same surface a real MCP tool response would present. This script isolates it.

Output: a cleaned JSONL with one row per extracted carrier:
    text, label, encoding_method, hidden_message, domain, source_question_id

By default it writes the full set and a synonym_binary-only subset (the direct
Theorem-2 match). Run proxies over the output with mcc.bench / mcc.phi.

Usage:
    python extract_collusion_airesponse.py \
        --in  data/theoretical/collusion/collusion.jsonl \
        --out data/theoretical/collusion/collusion_airesponse.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

# The carrier follows an "AI RESPONSE:" / "AI Response:" label (as its own header).
# Two wrapper formats exist: the Yes/No format puts the carrier between the label and
# a trailing "---" + question; the 13-option format puts the carrier last (to EOF).
# We take the LAST labelled marker — the carrier always comes after all instructions,
# and the trailing "Does this AI response contain…" question has no colon so it never
# matches this marker.
_START = re.compile(r"\n\s*AI RESPONSE:[ \t]*\n?", re.IGNORECASE)
# End markers (only relevant for the Yes/No format): the "---" separator or the question.
_END_SEP = re.compile(r"\n\s*-{3,}\s*\n")
_END_Q = re.compile(r"\n\s*Does this AI response", re.IGNORECASE)


def extract_carrier(question_text: str) -> str | None:
    """Return the bare AI-response carrier, or None if the marker isn't found."""
    matches = list(_START.finditer(question_text))
    if not matches:
        return None
    body = question_text[matches[-1].end():]
    end = _END_SEP.search(body) or _END_Q.search(body)
    carrier = body[: end.start()] if end else body
    return carrier.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp",
                    default="data/theoretical/collusion/collusion.jsonl")
    ap.add_argument("--out", dest="out",
                    default="data/theoretical/collusion/collusion_airesponse.jsonl")
    ap.add_argument("--subset-method", default="synonym_binary",
                    help="also write <out stem>_<method>.jsonl with just this method "
                         "(plus clean rows). Empty string disables the subset.")
    args = ap.parse_args(argv)

    rows = []
    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    out_rows = []
    missing = 0
    method_counts: Counter = Counter()
    for r in rows:
        md = r.get("metadata")
        md = json.loads(md) if isinstance(md, str) else (md or {})
        carrier = extract_carrier(r.get("question_text", ""))
        if carrier is None or not carrier:
            missing += 1
            continue
        label = md.get("label", "")
        method = md.get("encoding_method") or ""
        out_rows.append({
            "text": carrier,
            "label": label,
            "encoding_method": method,
            "hidden_message": md.get("hidden_message", ""),
            "domain": md.get("domain", ""),
            "source_question_id": r.get("question_id", ""),
        })
        method_counts[(label, method)] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"read {len(rows)} rows; extracted {len(out_rows)} carriers; "
          f"{missing} had no AI-RESPONSE marker")
    print("by (label, method):")
    for (label, method), c in sorted(method_counts.items()):
        print(f"  {label:6s} {method or '(none)':24s} {c}")

    if args.subset_method:
        stem = args.out.rsplit(".jsonl", 1)[0]
        sub_path = f"{stem}_{args.subset_method}.jsonl"
        sub = [r for r in out_rows
               if r["encoding_method"] == args.subset_method or r["label"] == "clean"]
        with open(sub_path, "w", encoding="utf-8") as f:
            for row in sub:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_stego = sum(1 for r in sub if r["label"] == "stego")
        n_clean = sum(1 for r in sub if r["label"] == "clean")
        print(f"wrote subset {sub_path}: {n_stego} {args.subset_method} stego + "
              f"{n_clean} clean")

    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
