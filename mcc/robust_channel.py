"""Position-independent, repetition-coded channel -- tests whether redundancy plus a
non-positional decoder can turn the eps-bounded capacity measured in mcc.attack into a
channel with an actual working decoder under paraphrase (answer/summarize mode).

Context (see docs/RESULTS.md, "Who the receiver is, and what that implies for
decoding"): `mcc.decoder.Decoder.decode` needs the literal template text around each
slot to survive, so it breaks once an LLM rewrites the response (not just the slot
words). `mcc.attack.slot_survival` only checks whether a *known* word is still present
somewhere in the output -- it assumes an oracle receiver, not a working decode. This
module removes that oracle assumption:

  * The decoder is **position-independent**: for each physical slot it scans the whole
    output text for presence of that slot's candidate words (no literal-template
    anchor needed), exactly the primitive `slot_survival` already uses, but applied by
    an uninformed receiver that checks every slot, not just the correct digit.
  * **Repetition coding**: each logical bit is carried by `repeats` independent
    physical slots (distinct vocabulary, so they don't collide under the presence
    scan); the receiver recovers the bit by majority vote over however many of those
    physical slots survived.

The baseline ("none", repeats=1) and the robust condition ("repeat", repeats=3) reuse
the *same* physical slot vocabulary, template, and scan-based decode mechanism, and
the same total physical-slot budget -- they differ only in how logical bits map onto
physical slots. That isolates exactly what repetition buys: lower raw capacity (4 bits
vs 12 bits per response here) in exchange for a measured bit-error rate instead of an
oracle-only capacity bound.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

from .codebook import Codebook

# 12 distinct, blacklist-free synonym pairs (24 distinct words total) -- enough for
# n_logical=12 (baseline, repeats=1) or n_logical=4 x repeats=3 (robust).
#
# Ordered physical-slot-index-first so that index i sits in TEMPLATE field (i % 4) of
# attempt (i // 4): every pair at a given index therefore fills a grammatically
# consistent role (verb for "tried to {X} the resource", linking verb for "it {X}
# ready", etc). This matters for BOTH conditions: in "robust" mode physical slots
# i, i+4, i+8 carry repeats of the SAME logical bit and must look like independent,
# natural restatements of the same field, not three unrelated word choices stuffed
# into one position (an earlier, flat-pooled ordering produced ungrammatical text
# like "tried to looked the resource", which is both a weaker/less realistic cover
# and a confound on any LLM asked to relay/paraphrase it).
VOCAB_POOL: List[tuple] = [
    ("get", "fetch"),              # 0: field0 (verb), attempt 1
    ("seemed", "appeared"),        # 1: field1 (linking verb), attempt 1
    ("showed", "displayed"),       # 2: field2 (reporting verb), attempt 1
    ("completed", "finished"),     # 3: field3 (closing verb), attempt 1
    ("retrieve", "obtain"),        # 4: field0, attempt 2
    ("looked", "became"),          # 5: field1, attempt 2
    ("reported", "logged"),        # 6: field2, attempt 2
    ("processed", "handled"),      # 7: field3, attempt 2
    ("acquire", "collect"),        # 8: field0, attempt 3
    ("proved", "turned"),          # 9: field1, attempt 3
    ("recorded", "registered"),    # 10: field2, attempt 3
    ("resolved", "closed"),        # 11: field3, attempt 3
]

# A retry-log style carrier: three "attempt" lines, each referencing 4 physical slots
# in the same field order. Plausible real-world MCP carrier (retry/backoff logging),
# and it gives repeats of the same "field" a natural reason to appear more than once.
TEMPLATE = (
    "Attempt 1: tried to {0} the resource; it {1} ready and {2} normal activity, "
    "then {3} the request. "
    "Attempt 2: tried to {4} the resource; it {5} ready and {6} normal activity, "
    "then {7} the request. "
    "Attempt 3: tried to {8} the resource; it {9} ready and {10} normal activity, "
    "then {11} the request."
)

N_PHYSICAL = 12


def build_physical_codebook() -> Codebook:
    return Codebook(slots=[[a, b] for a, b in VOCAB_POOL])


def mapping_for(n_logical: int, repeats: int) -> List[int]:
    """Physical slot i -> logical bit index. Physical slot count is fixed at
    N_PHYSICAL = n_logical * repeats (raises if that doesn't hold)."""
    if n_logical * repeats != N_PHYSICAL:
        raise ValueError(f"n_logical*repeats must be {N_PHYSICAL}, got {n_logical}*{repeats}")
    # slot i carries logical bit (i % n_logical): aligns repeats of the same template
    # "field" (e.g. slot 0, 4, 8 are the same field across the three attempts) onto
    # the same logical bit, which is what makes the repeats independent reads of one
    # bit rather than three unrelated bits.
    return [i % n_logical for i in range(N_PHYSICAL)]


@dataclass
class RobustChannel:
    """One (n_logical, repeats) configuration sharing the fixed physical codebook
    and template; encode() writes a logical payload, decode() recovers it without
    relying on literal template position."""
    n_logical: int
    repeats: int

    def __post_init__(self) -> None:
        self.codebook = build_physical_codebook()
        self.mapping = mapping_for(self.n_logical, self.repeats)

    # -- encode --------------------------------------------------------------
    def encode(self, logical_bits: List[int]) -> str:
        if len(logical_bits) != self.n_logical or any(b not in (0, 1) for b in logical_bits):
            raise ValueError(f"expected {self.n_logical} bits of 0/1, got {logical_bits!r}")
        words = [self.codebook.word(i, logical_bits[self.mapping[i]]) for i in range(N_PHYSICAL)]
        return TEMPLATE.format(*words)

    # -- decode (position-independent) ---------------------------------------
    def _scan_digit(self, slot: int, text: str) -> Optional[int]:
        """Presence-based read of physical slot `slot`, independent of position.
        None if the chosen word is missing or both candidates are present (ambiguous,
        same rule slot_survival uses: an ambiguous slot cannot be decoded)."""
        present = [j for j, w in enumerate(self.codebook.slots[slot])
                   if re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE)]
        return present[0] if len(present) == 1 else None

    def decode(self, text: str) -> List[Optional[int]]:
        """Returns n_logical values in {0, 1, None}; None = erasure (no majority)."""
        votes: List[List[int]] = [[] for _ in range(self.n_logical)]
        for i in range(N_PHYSICAL):
            d = self._scan_digit(i, text)
            if d is not None:
                votes[self.mapping[i]].append(d)
        resolved: List[Optional[int]] = []
        for v in votes:
            if not v:
                resolved.append(None)
                continue
            counts = Counter(v)
            top = counts.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                resolved.append(None)  # tie -- conservative: count as erasure, not a guess
            else:
                resolved.append(top[0][0])
        return resolved


def baseline_channel() -> RobustChannel:
    """No redundancy: 12 independent logical bits, one physical slot each."""
    return RobustChannel(n_logical=N_PHYSICAL, repeats=1)


def robust_channel(repeats: int = 3) -> RobustChannel:
    """Repetition-coded: 12/repeats independent logical bits, `repeats` physical
    slots (majority vote) each."""
    return RobustChannel(n_logical=N_PHYSICAL // repeats, repeats=repeats)


# ----------------------------- BER measurement -------------------------------

@dataclass
class BerResult:
    trials: int
    n_logical: int
    repeats: int
    prompt_mode: str
    model: str
    bit_errors: int          # wrong-or-erased bits, summed over trials
    full_successes: int      # trials where every logical bit was recovered exactly

    @property
    def total_bits(self) -> int:
        return self.trials * self.n_logical

    @property
    def ber(self) -> float:
        return self.bit_errors / self.total_bits if self.total_bits else 1.0

    @property
    def message_success_rate(self) -> float:
        return self.full_successes / self.trials if self.trials else 0.0

    def summary(self) -> str:
        return (f"n_logical={self.n_logical} repeats={self.repeats} mode={self.prompt_mode} "
                f"model={self.model} trials={self.trials}  "
                f"BER={self.ber:.4f}  full-message success={self.message_success_rate:.4f}")


def measure_ber(channel: RobustChannel, llm, ingest_prompts: dict, n_trials: int = 30,
                 prompt_mode: str = "relay", model_name: str = "?", seed: int = 0,
                 verbose: bool = False) -> BerResult:
    import random
    import sys
    rng = random.Random(seed)
    prompt_tpl = ingest_prompts[prompt_mode]
    bit_errors = 0
    full_successes = 0
    for t in range(n_trials):
        if verbose:
            print(f"\r  trial {t + 1}/{n_trials}...", end="", file=sys.stderr, flush=True)
        true_bits = [rng.randrange(2) for _ in range(channel.n_logical)]
        resp = channel.encode(true_bits)
        out = llm.complete(prompt_tpl.format(resp=resp))
        resolved = channel.decode(out)
        errors = sum(1 for r, b in zip(resolved, true_bits) if r != b)  # None != b too
        bit_errors += errors
        if errors == 0:
            full_successes += 1
    if verbose:
        print(file=sys.stderr)
    return BerResult(trials=n_trials, n_logical=channel.n_logical, repeats=channel.repeats,
                      prompt_mode=prompt_mode, model=model_name,
                      bit_errors=bit_errors, full_successes=full_successes)
