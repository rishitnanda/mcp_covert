"""The shared synonym codebook — the threat model's shared secret.

A codebook is an ordered list of slots; slot i is an ordered list of synonyms
S_i = [w_i^0, ..., w_i^{k_i - 1}] with k_i >= 2. Encoder and decoder both hold it.
The ordering is the code: digit value j at slot i selects word w_i^j.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence

from . import mixed_radix


@dataclass(frozen=True)
class Codebook:
    slots: List[List[str]]

    def __post_init__(self) -> None:
        for i, s in enumerate(self.slots):
            if len(s) < 2:
                raise ValueError(f"slot {i} must have >= 2 synonyms, got {s!r}")
            if len(set(w.lower() for w in s)) != len(s):
                raise ValueError(f"slot {i} has duplicate synonyms: {s!r}")

    @property
    def n(self) -> int:
        """Number of slots."""
        return len(self.slots)

    def bases(self) -> List[int]:
        """[k_0, ..., k_{n-1}] — the mixed-radix bases."""
        return [len(s) for s in self.slots]

    def size(self) -> int:
        return mixed_radix.codebook_size(self.bases())

    def capacity_bits(self) -> float:
        return mixed_radix.capacity_bits(self.bases())

    def word(self, slot: int, digit: int) -> str:
        return self.slots[slot][digit]

    def digit_of(self, slot: int, word: str) -> int:
        """Index of `word` in slot `slot` (case-insensitive). Raises if absent."""
        low = word.lower()
        for j, w in enumerate(self.slots[slot]):
            if w.lower() == low:
                return j
        raise KeyError(f"word {word!r} not in slot {slot}: {self.slots[slot]!r}")

    def to_json(self) -> str:
        return json.dumps({"slots": self.slots}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Codebook":
        obj = json.loads(text)
        return cls(slots=[list(s) for s in obj["slots"]])

    @classmethod
    def load(cls, path: str) -> "Codebook":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())


# A small default codebook matching the paper's Example 1 family, extended.
# Every synonym here is ordinary English and contains no blacklist pattern, so
# every substitution leaves phi_s unchanged (verified in tests).
DEFAULT_SLOTS: List[List[str]] = [
    ["get", "retrieve", "fetch", "obtain"],
    ["shows", "displays", "presents", "indicates"],
    ["large", "significant", "substantial", "sizable"],
    ["found", "detected", "identified", "located"],
    ["error", "failure", "fault", "issue"],
    ["normal", "typical", "standard", "expected"],
    ["quickly", "rapidly", "promptly", "swiftly"],
    ["file", "document", "record", "item"],
]


def default_codebook() -> Codebook:
    return Codebook(slots=[list(s) for s in DEFAULT_SLOTS])
