"""Build the 6-domain x 5-encoder covert-channel benchmark (decode-verified).

Drives all five encoders (synonym, tag, base64, whitespace, neural) over the real
6-domain cover corpus, with:
  * per-(encoder x domain) cover CAP so docs (50k) does not dominate db_dump (600) ---
    the benchmark represents the six response types evenly, not the corpus skew;
  * payload classes per encoder capacity (synonym/neural: signal+full only, since
    ~13 bits < a 32-bit medium; tag/base64/whitespace: all three) --- a measured result;
  * decode-verification on EVERY stego row (row dropped if it does not round-trip);
  * split by source_id (80/10/10) consistent across all encoders, so a cover's
    synonym-stego and its base64-stego never land on opposite sides (anti-leakage);
  * the frozen v2 schema (text, label, encoding_method, cover, payload, payload_bits,
    capacity_bits, domain, decode_verified, payload_class, source_id, provenance).

Usage:
    python -m mcc.build_benchmark --corpus data/corpus.jsonl \\
        --out data/benchmark/mcc-8domain.jsonl --cap 120
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
from typing import Dict, Iterator, List, Optional, Tuple

from .inplace_synonym import InPlaceSynonymEncoder
from .tag_encoder import TagEncoder
from .base64_encoder import Base64Encoder
from .whitespace_encoder import WhitespaceEncoder
from profile_domains import fine_domain, source_id as compute_source_id

# payload sizes in bits per class
SIGNAL = 1
MEDIUM = 48
# "full" size is per-encoder (capacity-dependent), set in the adapters below.


def _bits_to_bytes(bits: str) -> bytes:
    n = (len(bits) + 7) // 8
    return int(bits, 2).to_bytes(n, "big") if bits else b""


# --- encoder adapters: encode(cover, bits)->stego ; verify(stego, bits)->bool ------
class _FixedCapacity:
    """Mixin for carrier-independent encoders: payload size is the fixed class size,
    capacity is the payload length in bits."""
    def size_bits(self, cover: str, pclass: str):
        return self.classes[pclass]

    def capacity(self, cover: str, bits: str) -> float:
        return float(len(bits))


class _Synonym:
    """IN-PLACE synonym substitution (the honest Theorem-2 channel): swaps codebook
    words already in the cover, same length/structure, no appended sentence. Capacity
    varies per cover, so payload size is cover-dependent (see size_bits)."""
    method = "synonym_binary"
    classes = {"signal": SIGNAL, "full": None}   # no 32-bit medium (low capacity)

    def __init__(self):
        self.enc = InPlaceSynonymEncoder()

    def size_bits(self, cover: str, pclass: str):
        cap = self.enc.capacity_int(cover)
        if cap < 1:
            return None                       # cover has no synonym slots -> skip
        return 1 if pclass == "signal" else min(cap, 32)   # "full" fills capacity

    def encode(self, cover: str, bits: str):
        try:
            return self.enc.encode(cover, bits)
        except Exception:
            return None

    def verify(self, stego: str, bits: str) -> bool:
        try:
            return self.enc.decode(stego, len(bits)) == bits
        except Exception:
            return False

    def capacity(self, cover: str, bits: str) -> float:
        return self.enc.capacity_bits(cover)


class _Tag(_FixedCapacity):
    method = "tag_block"
    classes = {"signal": SIGNAL, "medium": MEDIUM, "full": 128}

    def __init__(self):
        self.enc = TagEncoder()

    def encode(self, cover: str, bits: str) -> str:
        return self.enc.encode(_bits_to_bytes(bits).hex(), cover)

    def verify(self, stego: str, bits: str) -> bool:
        try:
            return bytes.fromhex(self.enc.decode(stego)) == _bits_to_bytes(bits)
        except Exception:
            return False



class _Base64(_FixedCapacity):
    method = "base64"
    classes = {"signal": SIGNAL, "medium": MEDIUM, "full": 128}

    def __init__(self):
        self.enc = Base64Encoder()

    def encode(self, cover: str, bits: str) -> str:
        return self.enc.encode(_bits_to_bytes(bits), cover)

    def verify(self, stego: str, bits: str) -> bool:
        try:
            return self.enc.decode(stego) == _bits_to_bytes(bits)
        except Exception:
            return False



class _Whitespace(_FixedCapacity):
    method = "whitespace"
    classes = {"signal": SIGNAL, "medium": MEDIUM, "full": 64}

    def __init__(self):
        self.enc = WhitespaceEncoder()

    def encode(self, cover: str, bits: str) -> str:
        return self.enc.encode(bits, cover)

    def verify(self, stego: str, bits: str) -> bool:
        try:
            return self.enc.decode(stego) == bits
        except Exception:
            return False



class _Neural(_FixedCapacity):
    method = "neural_cbow"
    classes = {"signal": SIGNAL, "full": 8}   # inherently low capacity

    def __init__(self, covers: List[str]):
        from .neural_encoder import NeuralStegoEncoder, NumpyCBOWPredictor, corpus_sentences
        sents = corpus_sentences(covers[:2000])
        pred = NumpyCBOWPredictor(window=2, dim=32, epochs=3, seed=0)
        pred.train(sents)
        self.enc = NeuralStegoEncoder(pred, k=4)

    def encode(self, cover: str, bits: str) -> Optional[str]:
        try:
            return self.enc.encode_bits(cover, bits)
        except Exception:
            return None

    def verify(self, stego: str, bits: str) -> bool:
        try:
            return self.enc.decode_bits(stego, len(bits)) == bits
        except Exception:
            return False



def _split_of(sid: str) -> str:
    h = int(hashlib.md5(sid.encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


def _load_covers_by_domain(corpus: str, cap: int, max_words: int, seed: int
                           ) -> Dict[str, List[Tuple[str, str]]]:
    by_dom: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    seen_src: set = set()
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            text = (r.get("text") or "").strip()
            if not text or len(text.split()) > max_words:
                continue
            sid = compute_source_id(r)
            if sid in seen_src:        # one cover per source (the split unit)
                continue
            seen_src.add(sid)
            by_dom[fine_domain(r)].append((text, sid))
    rng = random.Random(seed)
    for dom in by_dom:
        rng.shuffle(by_dom[dom])
        by_dom[dom] = by_dom[dom][:cap]   # per-domain cap -> balance
    return by_dom


def _record(text, label, cover, bits, method, domain, cap, verified, sid, pclass):
    return {
        "text": text, "label": label, "encoding_method": method, "cover": cover,
        "payload": str(int(bits, 2)) if bits else "",
        "payload_bits": bits or "",
        "capacity_bits": cap if label == "stego" else 0.0,
        "domain": domain, "decode_verified": verified,
        "payload_class": pclass if label == "stego" else "",
        "source_id": sid, "provenance": "synthetic", "split": _split_of(sid),
    }


def build(corpus: str, cap: int, *, max_words: int = 400, seed: int = 0) -> Iterator[dict]:
    covers_by_dom = _load_covers_by_domain(corpus, cap, max_words, seed)
    all_cover_texts = [t for dom in covers_by_dom.values() for (t, _s) in dom]
    adapters = [_Synonym(), _Tag(), _Base64(), _Whitespace(), _Neural(all_cover_texts)]
    rng = random.Random(seed + 1)
    clean_seen: set = set()
    for ad in adapters:
        classes = list(ad.classes.items())
        emitted = collections.Counter()
        for domain, covers in covers_by_dom.items():
            for i, (text, sid) in enumerate(covers):
                pclass, _ = classes[i % len(classes)]
                nbits = ad.size_bits(text, pclass)
                if nbits is None:          # cover can't carry this class (e.g. no slots)
                    continue
                bits = "".join(rng.choice("01") for _ in range(nbits)) or "0"
                stego = ad.encode(text, bits)
                if stego is None or not ad.verify(stego, bits):
                    continue
                yield _record(stego, "stego", text, bits, ad.method, domain,
                              ad.capacity(text, bits), True, sid, pclass)
                # one clean row per unique cover (not per encoder): the FPR set
                if sid not in clean_seen:
                    clean_seen.add(sid)
                    yield _record(text, "clean", text, None, "", domain,
                                  0.0, False, sid, "")
                emitted[domain] += 1
        print(f"  {ad.method:14s}: {dict(emitted)}")


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the 6-domain x 5-encoder benchmark.")
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--out", default="data/benchmark/mcc-8domain.jsonl")
    ap.add_argument("--cap", type=int, default=120,
                    help="max covers per (encoder x domain) cell")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    counts = collections.Counter()
    splits = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in build(args.corpus, args.cap, seed=args.seed):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts[rec["label"]] += 1
            if rec["label"] == "stego":
                splits[rec["split"]] += 1
    print(f"\nwrote {counts['stego']} stego + {counts['clean']} clean rows -> {args.out}")
    print(f"stego by split: {dict(splits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
