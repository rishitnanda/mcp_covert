"""Trailing-whitespace covert encoder (an independent residual channel for Theorem 3).

Bits ride in trailing whitespace appended to the response: space = 0, tab = 1, one
whitespace char per bit, terminated by a newline. Invisible in most renderers and
stripped by no content blacklist, yet exactly recoverable. This is the residual channel
that survives synonym normalization (RESULTS.md: ~20 bits), promoted here from
mcc.mitigation logic into a real encoder + dataset.

Capacity is 1 bit per appended whitespace char, so it populates all payload classes.
"""

from __future__ import annotations

import argparse
import os
import random
import re
from typing import Iterator, Optional

ENCODING_METHOD = "whitespace"
_ZERO = " "    # space encodes bit 0
_ONE = "\t"    # tab encodes bit 1
_TRAILER_RE = re.compile(r"([ \t]+)\n?$")


class WhitespaceEncoder:
    def encode(self, bits: str, cover: str) -> str:
        if any(c not in "01" for c in bits):
            raise ValueError("bits must be a binary string")
        trailer = "".join(_ONE if b == "1" else _ZERO for b in bits)
        return cover.rstrip("\n") + "\n" + trailer + "\n"

    def decode(self, text: str) -> str:
        # Read the trailing whitespace run as bits (ignore a final newline).
        body = text[:-1] if text.endswith("\n") else text
        m = re.search(r"[ \t]+$", body)
        if not m:
            raise ValueError("no whitespace trailer found")
        run = m.group(0)
        return "".join("1" if c == _ONE else "0" for c in run)

    @staticmethod
    def capacity_bits(bits: str) -> float:
        return float(len(bits))


def _record(text, label, cover, bits: Optional[str], domain, cap, verified,
            source_id, payload_class) -> dict:
    return {
        "text": text, "label": label, "encoding_method": ENCODING_METHOD,
        "cover": cover,
        "payload": str(int(bits, 2)) if bits else "",
        "payload_bits": bits or "",
        "capacity_bits": cap if label == "stego" else 0.0,
        "domain": domain, "decode_verified": verified,
        "payload_class": payload_class if label == "stego" else "",
        "source_id": source_id, "provenance": "synthetic",
    }


def generate(covers, payloads, *, seed: int = 0) -> Iterator[dict]:
    """covers: iterable of (text, domain, source_id); payloads: (bitstring, class)."""
    enc = WhitespaceEncoder()
    rng = random.Random(seed)
    plist = list(payloads)
    for text, domain, sid in covers:
        bits, pclass = rng.choice(plist)
        stego = enc.encode(bits, text)
        if enc.decode(stego) != bits:
            continue
        cap = enc.capacity_bits(bits)
        yield _record(stego, "stego", text, bits, domain, cap, True, sid, pclass)
        yield _record(text, "clean", text, None, domain, cap, False, sid, "")


def _demo_main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Whitespace encoder self-test.")
    ap.parse_args(argv)
    enc = WhitespaceEncoder()
    cover = "Retrieved 3 files. The log shows normal activity."
    for bits in ("1", "0", "10110100", "1" * 20):
        stego = enc.encode(bits, cover)
        assert enc.decode(stego) == bits, f"round-trip failed for {bits}"
    print("whitespace round-trip OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo_main())
