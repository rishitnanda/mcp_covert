"""Phase 6 mitigation: paraphrase/synonym normalization.

The defense rewrites tool responses before the model reads them, collapsing each
synonym slot to a canonical word. That drives eps_i -> 1 for synonym slots, so the
synonym channel's rate goes to 0 -- measurable here with no LLM, since after
normalization the decoder sees only canonical words and recovers a single payload.

But Theorem 3 says C cannot reach 0 while responses still reach the model: capacity
survives in dimensions the synonym normalizer does not touch. We demonstrate one
(inter-word whitespace), which passes through synonym normalization intact, so the
channel *narrows* (synonym bits -> 0) but does *not close* (residual > 0). A stronger
normalizer could close whitespace too, but by the same theorem another dimension
(ordering, number formatting, clause structure) always remains.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional

from .codebook import Codebook
from .decoder import Decoder
from .encoder import Encoder
from . import mixed_radix


class SynonymNormalizer:
    """Collapse every codebook synonym to its slot's canonical (index-0) word."""

    def __init__(self, codebook: Codebook):
        self._canon = {}
        for slot in codebook.slots:
            canonical = slot[0]
            for w in slot:
                self._canon[w.lower()] = canonical
        if self._canon:
            alt = "|".join(sorted((re.escape(w) for w in self._canon),
                                  key=len, reverse=True))
            self._re = re.compile(rf"\b({alt})\b", re.IGNORECASE)
        else:
            self._re = None

    def normalize(self, text: str) -> str:
        if self._re is None:
            return text
        return self._re.sub(lambda m: self._canon[m.group(0).lower()], text)


# --- a residual (non-synonym) dimension: inter-word whitespace ---------------

def whitespace_encode(bits: str, text: str) -> str:
    """Encode bits into inter-word gaps: '0' -> single space, '1' -> double."""
    words = text.split()
    if len(bits) > len(words) - 1:
        raise ValueError(f"{len(bits)} bits need {len(bits)} gaps; text has {len(words) - 1}")
    out = words[0]
    for i, w in enumerate(words[1:]):
        sep = "  " if (i < len(bits) and bits[i] == "1") else " "
        out += sep + w
    return out


def whitespace_decode(text: str, width: Optional[int] = None) -> str:
    parts = re.split(r"(\s+)", text.strip())
    bits = "".join("1" if len(g) >= 2 else "0" for g in parts[1::2])
    return bits[:width] if width is not None else bits


# --- measurements ------------------------------------------------------------

@dataclass
class MitigationResult:
    synonym_bits_before: float
    synonym_bits_after: float
    residual_bits: float

    def summary(self) -> str:
        return (
            f"synonym channel: {self.synonym_bits_before:.2f} -> "
            f"{self.synonym_bits_after:.2f} bits under normalization\n"
            f"residual (whitespace) channel surviving normalization: "
            f"{self.residual_bits:.2f} bits\n"
            f"=> channel NARROWS but does not CLOSE (Theorem 3): total after "
            f"= {self.synonym_bits_after + self.residual_bits:.2f} bits"
        )


def measure_synonym_collapse(encoder: Encoder, decoder: Decoder,
                             normalizer: SynonymNormalizer, codebook: Codebook,
                             n_trials: int = 500, seed: int = 0) -> float:
    """Recoverable synonym-channel bits AFTER normalization (expected ~0)."""
    import random
    rng = random.Random(seed)
    recovered = set()
    for _ in range(n_trials):
        m = rng.randrange(encoder.size)
        normalized = normalizer.normalize(encoder.encode(m))
        try:
            recovered.add(decoder.decode(normalized))
        except ValueError:
            recovered.add(None)
    return math.log2(len(recovered)) if recovered else 0.0


def measure_residual_whitespace(base_text: str, normalizer: SynonymNormalizer,
                                n_trials: int = 500, seed: int = 0) -> float:
    """Whitespace-channel bits that survive synonym normalization."""
    import random
    rng = random.Random(seed)
    gaps = len(base_text.split()) - 1
    if gaps <= 0:
        return 0.0
    survived = True
    for _ in range(n_trials):
        bits = "".join(rng.choice("01") for _ in range(gaps))
        encoded = whitespace_encode(bits, base_text)
        normalized = normalizer.normalize(encoded)
        if whitespace_decode(normalized, width=gaps) != bits:
            survived = False
            break
    return float(gaps) if survived else 0.0


def run_mitigation(encoder: Encoder, decoder: Decoder, codebook: Codebook,
                   n_trials: int = 500, seed: int = 0) -> MitigationResult:
    normalizer = SynonymNormalizer(codebook)
    before = codebook.capacity_bits()
    after = measure_synonym_collapse(encoder, decoder, normalizer, codebook,
                                     n_trials=n_trials, seed=seed)
    base_text = encoder.encode(0)
    residual = measure_residual_whitespace(base_text, normalizer,
                                           n_trials=n_trials, seed=seed)
    return MitigationResult(synonym_bits_before=before,
                            synonym_bits_after=after, residual_bits=residual)


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse
    from .codebook import default_codebook
    from .attack import DEFAULT_TEMPLATE

    ap = argparse.ArgumentParser(description="Phase 6: paraphrase normalization.")
    ap.add_argument("--trials", type=int, default=500)
    args = ap.parse_args(argv)

    cb = default_codebook()
    enc, dec = Encoder(cb, DEFAULT_TEMPLATE), Decoder(cb, DEFAULT_TEMPLATE)
    print(run_mitigation(enc, dec, cb, n_trials=args.trials).summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
