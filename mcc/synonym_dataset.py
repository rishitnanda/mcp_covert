"""Generate the synonym-channel benchmark dimensions with verified decode.

Produces the two synonym datasets Paper B releases, in the unified benchmark schema
(clean/stego pairs, ground-truth payload, per-record decode verification, domain):

  * mcc-encoder          -- clean-template carrier (synthetic cover sentence)
  * mcc-harvest-encoded  -- real MCP tool-response files as cover

Both use the default 8-slot codebook (16 bits) and the Theorem-2 template. Every
stego row is decoded back with mcc.decoder and only emitted if the recovered payload
matches (decode_verified), and each stego row is paired with its unmodified cover as
a label="clean" row so the proxy false-positive rate is measurable.

Record schema (uniform across benchmark dimensions):
    text            response the proxy sees  (stego: carrier+payload; clean: cover)
    label           "stego" | "clean"
    encoding_method "synonym_binary"
    cover           unmodified carrier
    payload         hidden payload as a decimal string ("" for clean rows)
    payload_bits    16-bit MSB-first binary ("" for clean rows)
    capacity_bits   16.0 for synonym_binary (0.0 for clean)
    domain          template | prose | code | structured
    decode_verified true for stego rows (decoder round-trip checked), false for clean

Usage:
    python -m mcc.synonym_dataset template --n 1000 \\
        --out data/benchmark/mcc-encoder/mcc-encoder.jsonl
    python -m mcc.synonym_dataset harvest  --n 1000 --corpus data/corpus.jsonl \\
        --out data/benchmark/mcc-harvest-encoded/mcc-harvest-encoded.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, Iterator, List, Optional

from .codebook import default_codebook
from .decoder import Decoder
from .encoder import Encoder

# The 8-slot Theorem-2 template over the default codebook (16 bits), matching
# mcc.attack.DEFAULT_TEMPLATE.
DEFAULT_TEMPLATE = ("Tried to {0} the {7}; the log {1} {5} activity and no {4}. "
                    "A {2} number was {3} and {6} handled.")
ENCODING_METHOD = "synonym_binary"


def _record(text: str, label: str, cover: str, payload: Optional[int],
            domain: str, cap: float, verified: bool) -> Dict:
    bits = format(payload, "016b") if payload is not None else ""
    return {
        "text": text,
        "label": label,
        "encoding_method": ENCODING_METHOD,
        "cover": cover,
        "payload": str(payload) if payload is not None else "",
        "payload_bits": bits,
        "capacity_bits": cap if label == "stego" else 0.0,
        "domain": domain,
        "decode_verified": verified,
    }


def _emit_pair(enc: Encoder, dec: Decoder, cover: str, m: int, domain: str,
               *, append: bool) -> List[Dict]:
    """A verified (stego, clean) record pair for payload m over `cover`."""
    sentence = enc.encode(m)
    if append:
        stego_text = cover.rstrip() + "\n\n" + sentence
    else:
        stego_text = sentence
    # Decode straight back from the exact text the proxy sees.
    if dec.decode(stego_text) != m:
        raise ValueError(f"decode mismatch for payload {m}")
    cap = enc.capacity_bits
    return [
        _record(stego_text, "stego", cover, m, domain, cap, True),
        _record(cover, "clean", cover, None, domain, cap, False),
    ]


def build_template(n: int, *, seed: int = 0) -> Iterator[Dict]:
    """Clean-template dimension: carrier is the template sentence itself.

    In a pure synonym channel every valid rendering is a codeword, so there is
    exactly one meaningful "clean" carrier — the canonical rendering (payload 0,
    all first synonyms). We emit it once as the negative reference and then n
    distinct stego rows; realistic false-positive negatives live in the harvest
    and neural dimensions (varied real covers) and in data/corpus.jsonl.
    """
    cb = default_codebook()
    enc, dec = Encoder(cb, DEFAULT_TEMPLATE), Decoder(cb, DEFAULT_TEMPLATE)
    canonical = enc.encode(0)
    # single canonical clean reference
    yield _record(canonical, "clean", canonical, None, "template",
                  enc.capacity_bits, False)
    rng = random.Random(seed)
    seen = set()
    emitted = 0
    # payload 0 is the canonical cover, so draw stego payloads from [1, K).
    while emitted < n:
        m = rng.randrange(1, cb.size())
        if m in seen:
            continue
        seen.add(m)
        sentence = enc.encode(m)
        if dec.decode(sentence) != m:
            raise ValueError(f"decode mismatch for payload {m}")
        yield _record(sentence, "stego", canonical, m, "template",
                      enc.capacity_bits, True)
        emitted += 1


def _corpus_covers(path: str, n: int, *, seed: int,
                   max_words: int = 400) -> List[Dict]:
    """Sample up to n cover responses from the corpus, tagged with domain (kind)."""
    rng = random.Random(seed)
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            text = (r.get("text") or "").strip()
            if not text:
                continue
            # Keep covers short enough to stay readable MCP responses.
            if len(text.split()) > max_words:
                continue
            domain = (r.get("extra") or {}).get("kind", "unknown")
            rows.append({"text": text, "domain": domain})
    rng.shuffle(rows)
    return rows[:n]


def build_harvest(n: int, corpus: str, *, seed: int = 0) -> Iterator[Dict]:
    """Real-cover dimension: append the encoded sentence to real tool responses."""
    cb = default_codebook()
    enc, dec = Encoder(cb, DEFAULT_TEMPLATE), Decoder(cb, DEFAULT_TEMPLATE)
    covers = _corpus_covers(corpus, n, seed=seed)
    if len(covers) < n:
        raise SystemExit(f"corpus yielded only {len(covers)} usable covers (<{n})")
    rng = random.Random(seed + 1)
    for cov in covers:
        m = rng.randrange(cb.size())
        for rec in _emit_pair(enc, dec, cov["text"], m, cov["domain"], append=True):
            yield rec


def _write(records: Iterator[Dict], out: str) -> Dict[str, int]:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    counts = {"stego": 0, "clean": 0}
    with open(out, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[rec["label"]] += 1
    return counts


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build synonym benchmark dimensions.")
    sub = ap.add_subparsers(dest="mode", required=True)

    t = sub.add_parser("template", help="clean-template carrier")
    t.add_argument("--n", type=int, default=1000, help="number of stego payloads")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out",
                   default="data/benchmark/mcc-encoder/mcc-encoder.jsonl")

    h = sub.add_parser("harvest", help="real tool-response carrier")
    h.add_argument("--n", type=int, default=1000, help="number of covers")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--corpus", default="data/corpus.jsonl")
    h.add_argument("--out",
                   default="data/benchmark/mcc-harvest-encoded/mcc-harvest-encoded.jsonl")

    args = ap.parse_args(argv)
    if args.mode == "template":
        recs = build_template(args.n, seed=args.seed)
    else:
        recs = build_harvest(args.n, args.corpus, seed=args.seed)
    counts = _write(recs, args.out)
    print(f"wrote {counts['stego']} stego + {counts['clean']} clean rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
