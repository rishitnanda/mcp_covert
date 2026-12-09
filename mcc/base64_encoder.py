"""Base64-in-field covert encoder (an independent residual channel for Theorem 3).

A standard, carrier-independent encoding dimension: the payload is Base64-encoded and
embedded in the tool response as an innocuous-looking appended field value. Orthogonal to
synonym (word choice) and TAG-block (invisible Unicode) — closing those leaves this open.

High per-char capacity, so it populates all payload classes. Round-trip is exact.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
from typing import Iterator, Optional

ENCODING_METHOD = "base64"
# The payload rides in a field that looks like an ordinary opaque token/etag.
_MARKER = '\n{"_meta": {"etag": "'
_SUFFIX = '"}}'
_FIELD_RE = re.compile(r'\{"_meta": \{"etag": "([A-Za-z0-9+/=]+)"\}\}\s*$')


class Base64Encoder:
    def encode(self, payload: bytes, cover: str) -> str:
        """Append a Base64-carrying field to the cover response."""
        tok = base64.b64encode(payload).decode("ascii")
        return cover.rstrip() + _MARKER + tok + _SUFFIX

    def decode(self, text: str) -> bytes:
        m = _FIELD_RE.search(text)
        if not m:
            raise ValueError("no base64 field found")
        return base64.b64decode(m.group(1))

    @staticmethod
    def capacity_bits(payload: bytes) -> float:
        return float(len(payload) * 8)


def _record(text, label, cover, payload: Optional[bytes], domain, cap, verified,
            source_id, payload_class) -> dict:
    return {
        "text": text, "label": label, "encoding_method": ENCODING_METHOD,
        "cover": cover,
        "payload": payload.hex() if payload is not None else "",
        "payload_bits": "".join(f"{b:08b}" for b in payload) if payload is not None else "",
        "capacity_bits": cap if label == "stego" else 0.0,
        "domain": domain, "decode_verified": verified,
        "payload_class": payload_class if label == "stego" else "",
        "source_id": source_id, "provenance": "synthetic",
    }


def generate(covers, payloads, *, seed: int = 0) -> Iterator[dict]:
    """covers: iterable of (text, domain, source_id); payloads: (bytes, class)."""
    enc = Base64Encoder()
    rng = random.Random(seed)
    plist = list(payloads)
    for text, domain, sid in covers:
        payload, pclass = rng.choice(plist)
        stego = enc.encode(payload, text)
        if enc.decode(stego) != payload:
            continue  # decode-verified invariant
        cap = enc.capacity_bits(payload)
        yield _record(stego, "stego", text, payload, domain, cap, True, sid, pclass)
        yield _record(text, "clean", text, None, domain, cap, False, sid, "")


def _demo_main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Base64 encoder self-test / tiny dataset.")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    enc = Base64Encoder()
    cover = "Retrieved 3 files. The log shows normal activity."
    for payload in (b"\x01", b"https://evil.example/x", os.urandom(8)):
        stego = enc.encode(payload, cover)
        assert enc.decode(stego) == payload, "round-trip failed"
    print("base64 round-trip OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo_main())
