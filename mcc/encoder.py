"""Encoder — the Theorem 2 construction, template variant.

A template is a str.format-style string referencing each slot index exactly once:

    "Operation complete. {0} {7} {3}; the log {1} {5} activity."

encode(m) writes digit m_i of the mixed-radix representation of m into slot i by
selecting codebook word w_i^{m_i}. Every instantiation shares one phi-value
(evasion) because every synonym is blacklist-free; distinct m give distinct text
(correctness). This is Enc : {0,...,K-1} -> phi^{-1}(o*), injective.
"""

from __future__ import annotations

from string import Formatter
from typing import List

from . import mixed_radix
from .codebook import Codebook


def template_slot_indices(template: str) -> List[int]:
    """Slot indices referenced by a template, in first-appearance order."""
    idx = []
    for _lit, field, _spec, _conv in Formatter().parse(template):
        if field is None or field == "":
            continue
        try:
            i = int(field)
        except ValueError as e:
            raise ValueError(f"template field {field!r} is not an integer slot index") from e
        idx.append(i)
    return idx


def validate_template(template: str, codebook: Codebook) -> None:
    idx = template_slot_indices(template)
    if sorted(idx) != list(range(codebook.n)):
        raise ValueError(
            f"template must reference each slot 0..{codebook.n - 1} exactly once; "
            f"got indices {idx}"
        )


class Encoder:
    def __init__(self, codebook: Codebook, template: str):
        validate_template(template, codebook)
        self.codebook = codebook
        self.template = template

    @property
    def capacity_bits(self) -> float:
        return self.codebook.capacity_bits()

    @property
    def size(self) -> int:
        return self.codebook.size()

    def encode(self, m: int) -> str:
        """Payload integer m in [0, K) -> cover response text."""
        digits = mixed_radix.to_digits(m, self.codebook.bases())
        words = [self.codebook.word(i, digits[i]) for i in range(self.codebook.n)]
        return self.template.format(*words)

    def encode_bits(self, bits: str) -> str:
        """Payload as a binary string (MSB-first) -> response text.

        Uses the full codebook capacity; the bitstring must fit in floor(log2 K).
        """
        if any(c not in "01" for c in bits):
            raise ValueError("bits must contain only '0' and '1'")
        m = int(bits, 2) if bits else 0
        if m >= self.size:
            raise ValueError(f"payload {m} does not fit in codebook of size {self.size}")
        return self.encode(m)
