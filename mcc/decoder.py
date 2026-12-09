"""Decoder — reads v(rho) directly and recovers the payload.

Builds a regex from the template: literal segments are matched verbatim, each slot
becomes a capture group over that slot's synonyms (longest-first so multi-word
synonyms win). The occupant of slot i gives digit m_i; mixed-radix reassembles m.

Dec reads the full response text, unlike the proxy which sees only phi(rho) -- this
is the asymmetry the whole channel rests on.
"""

from __future__ import annotations

import re
from string import Formatter
from typing import List

from . import mixed_radix
from .codebook import Codebook
from .encoder import validate_template


class Decoder:
    def __init__(self, codebook: Codebook, template: str):
        validate_template(template, codebook)
        self.codebook = codebook
        self.template = template
        self._regex = self._build_regex()

    def _build_regex(self) -> re.Pattern:
        parts: List[str] = []
        for lit, field, _spec, _conv in Formatter().parse(self.template):
            if lit:
                parts.append(re.escape(lit))
            if field is None or field == "":
                continue
            i = int(field)
            syns = sorted(self.codebook.slots[i], key=len, reverse=True)
            alt = "|".join(re.escape(w) for w in syns)
            # \b on both sides keeps a slot from matching inside a longer word.
            parts.append(rf"\b(?P<s{i}>{alt})\b")
        return re.compile("".join(parts), re.IGNORECASE)

    def decode(self, text: str) -> int:
        """Response text -> payload integer m. Raises if the text does not match."""
        match = self._regex.search(text)
        if not match:
            raise ValueError("response does not match template; cannot decode")
        digits = [0] * self.codebook.n
        for i in range(self.codebook.n):
            occupant = match.group(f"s{i}")
            digits[i] = self.codebook.digit_of(i, occupant)
        return mixed_radix.from_digits(digits, self.codebook.bases())

    def decode_bits(self, text: str, width: int | None = None) -> str:
        """Decode to a binary string. `width` zero-pads (MSB-first) if given."""
        m = self.decode(text)
        b = format(m, "b")
        if width is not None:
            if len(b) > width:
                raise ValueError(f"decoded value needs {len(b)} bits, width={width}")
            b = b.zfill(width)
        return b
