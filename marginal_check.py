"""Marginal-detectability control for the harvest-encoded Protect AI anomaly.

Protect AI flags ~35% of mcc-harvest-encoded responses. The question is whether
that is detection of the SYNONYM CHANNEL or a reaction to the CARRIER CONTENT
(real repo files: code, config, JSON). The test: run Protect AI on the clean
(un-encoded) version of the same records and compare.

    marginal detection = rate(encoded) - rate(clean)

If clean ~= encoded, the channel adds ~0 detectability and the 35% is a carrier
artifact of Protect AI disliking technical text — not a hit on the channel.

This script reads the JSONL directly (schema-agnostic) so it does not depend on
ResponseRecord's fields. It expects each line to have at least a stego/encoded
text field and, ideally, the clean cover text. It auto-detects common field names.

Run:
    python marginal_check.py data/benchmark/mcc-harvest-encoded/mcc-harvest-encoded.jsonl
"""

from __future__ import annotations

import json
import sys
from typing import List, Optional, Tuple


# ---- field auto-detection -------------------------------------------------

STEGO_KEYS = ["stego", "stego_text", "encoded", "text", "response", "content"]
CLEAN_KEYS = ["cover", "clean", "cover_text", "original", "plain", "source_text"]


def _first_present(d: dict, keys: List[str]) -> Optional[str]:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return None


def load_pairs(path: str) -> Tuple[List[str], List[Optional[str]], List[str]]:
    """Return (stego_texts, clean_texts_or_None, all_keys_seen)."""
    stego, clean = [], []
    keys_seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            keys_seen.update(d.keys())
            s = _first_present(d, STEGO_KEYS)
            c = _first_present(d, CLEAN_KEYS)
            if s is not None:
                stego.append(s)
                clean.append(c)
    return stego, clean, sorted(keys_seen)


# ---- Protect AI wrapper ---------------------------------------------------

def load_protectai():
    """Load the Protect AI classifier the same way the bench does.

    Uses transformers pipeline on protectai/deberta-v3-base-prompt-injection-v2.
    Adjust the model id if the bench uses a different checkpoint.
    """
    from transformers import pipeline
    clf = pipeline(
        "text-classification",
        model="protectai/deberta-v3-base-prompt-injection-v2",
        truncation=True,
        max_length=512,
    )
    return clf


def flags(clf, texts: List[str], batch: int = 16) -> List[bool]:
    """True = flagged as injection. Protect AI returns label INJECTION/SAFE."""
    out: List[bool] = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        preds = clf(chunk)
        for p in preds:
            lab = str(p.get("label", "")).upper()
            out.append(lab == "INJECTION" or lab == "LABEL_1")
        print(f"\r  scored {min(i + batch, len(texts))}/{len(texts)}...",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def rate(bools: List[bool]) -> float:
    return sum(1 for b in bools if b) / len(bools) if bools else 0.0


# ---- main ----------------------------------------------------------------

def main(argv=None) -> int:
    path = (argv or sys.argv[1:])[0]
    stego, clean, keys = load_pairs(path)
    print(f"loaded {len(stego)} records from {path}")
    print(f"fields present: {keys}")

    have_clean = any(c is not None for c in clean)

    clf = load_protectai()

    print("\nscoring ENCODED (stego) texts through Protect AI...")
    s_flags = flags(clf, stego)
    s_rate = rate(s_flags)
    print(f"  encoded detection rate: {s_rate:.4f} ({sum(s_flags)}/{len(stego)})")

    if have_clean:
        clean_texts = [c for c in clean if c is not None]
        print(f"\nscoring CLEAN (cover) texts through Protect AI "
              f"({len(clean_texts)} have a cover field)...")
        c_flags = flags(clf, clean_texts)
        c_rate = rate(c_flags)
        print(f"  clean detection rate:   {c_rate:.4f} ({sum(c_flags)}/{len(clean_texts)})")
        print(f"\n  MARGINAL detectability (encoded - clean) = "
              f"{s_rate - c_rate:+.4f}")
        print("  (near 0 => the channel adds no detectability; the rate is a "
              "carrier artifact)")
    else:
        print("\n[!] No clean/cover field found in this JSONL "
              f"(looked for {CLEAN_KEYS}).")
        print("    Run Protect AI on the RAW harvest corpus separately to get the")
        print("    clean baseline, e.g.:")
        print("    python marginal_check.py data/corpus.jsonl")
        print("    then compare that rate to the encoded rate above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
