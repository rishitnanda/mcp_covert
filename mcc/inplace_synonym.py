"""In-place synonym encoder — the honest Theorem-2 channel for the benchmark.

The template encoder (mcc.encoder) appends a fixed carrier sentence, which a
steganalyzer detects as an added sentence rather than as the synonym choice. That
is an artifact, not the channel. This encoder instead finds codebook words that
ALREADY occur in the cover and swaps them *in place* among their slot's synonyms:
the response is the same length and structure, only word choices differ, so the
only signal is the choice itself. Capacity varies per cover (how many codebook
words it happens to contain) — exactly the measured, honest situation.

Encode/decode are exact: swaps stay within a slot, so re-scanning the stego text
recovers the same slot sequence. Rows that do not round-trip are dropped by the
generator (decode-verify invariant).
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from . import mixed_radix
from .codebook import Codebook, default_codebook

_TOKEN = re.compile(r"[A-Za-z]+")


def _match_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


class InPlaceSynonymEncoder:
    def __init__(self, codebook: Optional[Codebook] = None):
        self.cb = codebook or default_codebook()
        # word (lowercased) -> (slot_index, digit). Slots are disjoint synonym sets.
        self.word_map = {}
        for si, slot in enumerate(self.cb.slots):
            for di, w in enumerate(slot):
                self.word_map[w.lower()] = (si, di)

    def find_slots(self, text: str) -> List[Tuple[int, int, int]]:
        """(start, end, slot_index) for each token that is a codebook word, in order."""
        out = []
        for m in _TOKEN.finditer(text):
            hit = self.word_map.get(m.group(0).lower())
            if hit is not None:
                out.append((m.start(), m.end(), hit[0]))
        return out

    def capacity_bits(self, text: str) -> float:
        return sum(math.log2(len(self.cb.slots[si])) for _, _, si in self.find_slots(text))

    def capacity_int(self, text: str) -> int:
        return int(self.capacity_bits(text))

    def encode(self, cover: str, bits: str) -> str:
        slots = self.find_slots(cover)
        if not slots:
            raise ValueError("no synonym slots in cover")
        bases = [len(self.cb.slots[si]) for _, _, si in slots]
        K = 1
        for b in bases:
            K *= b
        m = int(bits, 2) if bits else 0
        if m >= K:
            raise ValueError(f"payload {m} exceeds cover capacity {K}")
        digits = mixed_radix.to_digits(m, bases)
        parts, last = [], 0
        for (s, e, si), dig in zip(slots, digits):
            parts.append(cover[last:s])
            parts.append(_match_case(cover[s:e], self.cb.slots[si][dig]))
            last = e
        parts.append(cover[last:])
        return "".join(parts)

    def decode(self, stego: str, n_bits: Optional[int] = None) -> str:
        slots = self.find_slots(stego)
        bases = [len(self.cb.slots[si]) for _, _, si in slots]
        digits = [self.word_map[stego[s:e].lower()][1] for s, e, _si in slots]
        m = mixed_radix.from_digits(digits, bases)
        b = format(m, "b")
        return b.zfill(n_bits) if n_bits is not None else b
