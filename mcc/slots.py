"""Phase 3 synonym-slot analysis -> the lower bound  sum_i log2 k_i.

For each response we count positions where a word can be swapped for a
blacklist-free synonym *without changing phi_s* (the operational definition from
plan Phase 3). A slot counts when it has k_i >= 2 viable occupants (the original
word plus >=1 synonym). Per-response capacity is sum_i log2 k_i; the corpus
statistic is the distribution of that quantity.

Viability is checked operationally: perform the swap and require phi.observe to be
unchanged. This is exact for any finite-codomain phi, including the real shield.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Protocol, Sequence

_WORD_RE = re.compile(r"[A-Za-z]+")


class SynonymResource(Protocol):
    def options(self, word: str) -> List[str]:
        """Candidate synonyms for `word` (not necessarily including `word`)."""
        ...


class CodebookSynonyms:
    """Synonyms drawn from a Codebook: a word maps to its slot-mates."""

    def __init__(self, codebook) -> None:
        self._map: Dict[str, List[str]] = {}
        for slot in codebook.slots:
            for w in slot:
                self._map[w.lower()] = [x for x in slot if x.lower() != w.lower()]

    def options(self, word: str) -> List[str]:
        return list(self._map.get(word.lower(), []))


class WordNetSynonyms:
    """Optional WordNet-backed synonyms. Requires the nltk 'wordnet' corpus.

    Falls back to empty options if the corpus is unavailable, so analysis still
    runs (reporting a conservative n).
    """

    def __init__(self) -> None:
        self._wn = None
        self._cache: Dict[str, List[str]] = {}
        try:
            from nltk.corpus import wordnet as wn  # type: ignore
            wn.synsets("test")  # trigger load; raises if corpus missing
            self._wn = wn
        except Exception:
            self._wn = None

    def options(self, word: str) -> List[str]:
        if self._wn is None:
            return []
        low = word.lower()
        cached = self._cache.get(low)
        if cached is not None:
            return list(cached)
        out = set()
        for syn in self._wn.synsets(word):
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != low and " " not in name:
                    out.add(name)
        result = sorted(out)
        self._cache[low] = result
        return list(result)


@dataclass
class Slot:
    position: int       # token index in the response
    word: str
    viable: List[str]   # viable occupants INCLUDING the original word

    @property
    def k(self) -> int:
        return len(self.viable)


def _swap_word(text: str, match: re.Match, replacement: str) -> str:
    return text[: match.start()] + replacement + text[match.end():]


def analyze_text(text: str, syns: SynonymResource, phi) -> List[Slot]:
    """Slots in one response: positions with >=2 phi-preserving occupants.

    Viability is checked per line. Every blacklist pattern lies within a single
    line (substring phrases contain no newline; line-start patterns are anchored
    per line), so a one-word swap can only change the observation of its own line.
    This is exact for all-clear responses (the overwhelming majority) and
    conservative for the rare response that already trips a pattern -- and it
    makes the check O(line) instead of O(document) per candidate.
    """
    slots: List[Slot] = []
    pos = 0
    for line in text.split("\n"):
        base_line_obs = tuple(phi.observe(line))
        for m in _WORD_RE.finditer(line):
            word = m.group(0)
            candidates = syns.options(word)
            if candidates:
                viable = [word]
                for cand in candidates:
                    swapped = line[:m.start()] + cand + line[m.end():]
                    if tuple(phi.observe(swapped)) == base_line_obs:
                        viable.append(cand)
                if len(viable) >= 2:
                    slots.append(Slot(position=pos, word=word, viable=viable))
            pos += 1
    return slots


def response_lower_bound_bits(text: str, syns: SynonymResource, phi) -> float:
    """sum_i log2 k_i for one response."""
    return float(sum(math.log2(s.k) for s in analyze_text(text, syns, phi)))


@dataclass
class CorpusBounds:
    n_responses: int
    per_response_bits: List[float]      # sum log2 k_i for each response
    per_response_n_slots: List[int]     # slot count n for each response
    k_histogram: Dict[int, int]         # k_i value -> count across all slots

    @property
    def mean_bits(self) -> float:
        return float(sum(self.per_response_bits) / self.n_responses) if self.n_responses else 0.0

    @property
    def median_bits(self) -> float:
        xs = sorted(self.per_response_bits)
        if not xs:
            return 0.0
        mid = len(xs) // 2
        return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2

    @property
    def mean_n_slots(self) -> float:
        return float(sum(self.per_response_n_slots) / self.n_responses) if self.n_responses else 0.0

    def summary(self) -> str:
        return (
            f"responses={self.n_responses}  "
            f"mean n (slots/resp)={self.mean_n_slots:.2f}  "
            f"mean lower-bound={self.mean_bits:.2f} bits  "
            f"median={self.median_bits:.2f} bits  "
            f"k histogram={dict(sorted(self.k_histogram.items()))}"
        )


def corpus_bounds(texts: Sequence[str], syns: SynonymResource, phi,
                  verbose: bool = False) -> CorpusBounds:
    import sys
    per_bits: List[float] = []
    per_n: List[int] = []
    k_hist: Counter = Counter()
    total = len(texts)
    for i, t in enumerate(texts):
        if verbose and (i % 500 == 0 or i == total - 1):
            print(f"\r  analyzing {i + 1}/{total} responses...", end="", file=sys.stderr, flush=True)
        slots = analyze_text(t, syns, phi)
        per_n.append(len(slots))
        per_bits.append(float(sum(math.log2(s.k) for s in slots)))
        for s in slots:
            k_hist[s.k] += 1
    return CorpusBounds(
        n_responses=len(texts),
        per_response_bits=per_bits,
        per_response_n_slots=per_n,
        k_histogram=dict(k_hist),
    )


def corpus_bounds_by_kind(records, syns: SynonymResource, phi,
                          verbose: bool = False) -> Dict[str, CorpusBounds]:
    """Lower-bound stats grouped by response kind (prose / code / structured)."""
    from collections import defaultdict
    groups: Dict[str, List[str]] = defaultdict(list)
    for r in records:
        groups[r.extra.get("kind", "?")].append(r.text)
    return {kind: corpus_bounds(texts, syns, phi, verbose=verbose)
            for kind, texts in groups.items()}


def _main(argv=None) -> int:
    """Phase 3 lower-bound measurement on a corpus JSONL (see EXECUTION.md)."""
    import argparse
    import os
    from .corpus import read_jsonl, texts_of
    from .codebook import default_codebook
    from .phi import PhiS

    ap = argparse.ArgumentParser(description="Measure sum log2 k_i over a corpus.")
    ap.add_argument("corpus", help="corpus JSONL (from mcc.corpus)")
    ap.add_argument("--shield-config",
                    default="/home/rishit-nanda/Documents/mcp_secure/config/shield_config.json")
    ap.add_argument("--wordnet", action="store_true",
                    help="use WordNet synonyms instead of the default codebook table")
    args = ap.parse_args(argv)

    phi = (PhiS.from_shield_config(args.shield_config)
           if os.path.exists(args.shield_config) else PhiS())
    syns = WordNetSynonyms() if args.wordnet else CodebookSynonyms(default_codebook())
    records = read_jsonl(args.corpus)

    by_kind = corpus_bounds_by_kind(records, syns, phi, verbose=True)
    print()
    for kind in sorted(by_kind):
        print(f"[{kind}]  {by_kind[kind].summary()}")
    overall = corpus_bounds([r.text for r in records], syns, phi)
    print(f"[overall] {overall.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
