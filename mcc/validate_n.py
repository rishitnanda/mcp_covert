"""Phase 3 Part C — LLM-validated synonym slot count `n`.

WordNet over-counts swappable slots because it offers synonyms that are
grammatically wrong or sense-wrong in context (e.g. "get" -> "acquire" inside
code, or a noun sense swapped into a verb position). `mcc.slots` already finds
the raw slots and their phi-preserving candidate occupants; this script adds the
missing step: it asks an LLM, per candidate, whether the swap is grammatically
valid AND meaning-preserving *in the slot's actual sentence*. Only candidates
that pass survive.

The result is the honest point estimate the paper cites: validated `n` (slots
that retain >=2 occupants after validation) and the validated lower bound
Sum log2 k_i over those slots. This replaces the "heavy discount of WordNet"
argument with a measurement.

Run:
    python -m mcc.validate_n data/corpus.jsonl \
        --backend ollama --model llama3.2:3b --sample 200

    # sanity check with no model (accepts every candidate -> reproduces raw WordNet n):
    python -m mcc.validate_n data/corpus.jsonl --backend mock --sample 50
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .corpus import read_jsonl
from .phi import PhiS
from .slots import WordNetSynonyms, CodebookSynonyms, Slot, analyze_text
from .codebook import default_codebook


# ----------------------------- the validation prompt -----------------------------

# One candidate swap, judged inside the sentence it actually occurs in. We keep
# the prompt tight and demand a bare yes/no so parsing is unambiguous. Both
# conditions (grammatical AND meaning-preserving) must hold for a "yes".
VALIDATE_TMPL = (
    "Task: judge a word substitution.\n"
    "Sentence: {sentence}\n"
    "Question: can \"{word}\" be replaced with \"{cand}\" here with no loss of "
    "grammatical correctness and no change in meaning?\n"
    "Respond with ONLY the single word YES or NO on its own, nothing else, no "
    "explanation. Your entire answer must be one word."
)


def _sentence_of(text: str, position: int) -> str:
    """Best-effort: return the line/sentence containing the slot's token.

    `analyze_text` numbers tokens across the whole response; we recover a local
    window so the LLM judges the swap in context, not in isolation. We split on
    lines first (matches how slots.py checks viability per line), then fall back
    to the whole text.
    """
    # token index -> which line it falls in
    pos = 0
    for line in text.split("\n"):
        toks = re.findall(r"[A-Za-z]+", line)
        if pos <= position < pos + len(toks):
            return line.strip()
        pos += len(toks)
    return text.strip()[:400]


# Phrases that contain "no" but are actually affirmations of the swap. We strip
# these before parsing so "No change in meaning, so yes" is not misread as "no".
_AFFIRM_NOISE = (
    "no change", "no loss", "no difference", "no issue", "no problem",
    "without changing", "without loss", "without any change",
)


def _parse_yes(reply: str) -> bool:
    """True iff the model's reply affirms the swap.

    Hardened against three failure modes seen with small models:
      1. preambles ("Yes, because ...") -> first-token check handles.
      2. affirmations that start with "no" ("No change in meaning, so valid")
         -> strip known affirmation-noise phrases before parsing.
      3. explicit yes/no appearing mid-reply -> whole-word search as fallback.
    """
    r = reply.strip().lower()
    if not r:
        return False

    # 1. clean first token
    m = re.search(r"[a-z]+", r)
    first = m.group(0) if m else ""
    if first in ("yes", "y", "true", "valid", "correct", "affirmative"):
        return True
    if first in ("no", "n", "false", "invalid", "incorrect", "negative"):
        return False

    # 2. remove affirmation-noise so a trailing yes/no is read correctly
    scrubbed = r
    for phrase in _AFFIRM_NOISE:
        scrubbed = scrubbed.replace(phrase, " ")

    has_yes = re.search(r"\byes\b", scrubbed) is not None
    has_no = re.search(r"\bno\b", scrubbed) is not None
    if has_yes and not has_no:
        return True
    if has_no and not has_yes:
        return False

    # 3. ambiguous (both or neither) -> conservative: reject.
    #    A tie means the model hedged; not counting it as valid keeps the
    #    validated n an honest lower estimate rather than inflating it.
    return False


# ----------------------------- the measurement -----------------------------

@dataclass
class ValidationResult:
    sample_size: int
    raw_slots_total: int                # slots before validation (>=2 occupants)
    validated_slots_total: int          # slots still >=2 occupants after validation
    candidates_tested: int              # non-original occupants checked by the LLM
    candidates_passed: int              # of those, judged valid
    raw_n_per_response: List[int]
    validated_n_per_response: List[int]
    raw_bits_per_response: List[float]
    validated_bits_per_response: List[float]
    model: str

    @property
    def pass_rate(self) -> float:
        return self.candidates_passed / self.candidates_tested if self.candidates_tested else 0.0

    @property
    def raw_mean_n(self) -> float:
        xs = self.raw_n_per_response
        return sum(xs) / len(xs) if xs else 0.0

    @property
    def validated_mean_n(self) -> float:
        xs = self.validated_n_per_response
        return sum(xs) / len(xs) if xs else 0.0

    @property
    def raw_mean_bits(self) -> float:
        xs = self.raw_bits_per_response
        return sum(xs) / len(xs) if xs else 0.0

    @property
    def validated_mean_bits(self) -> float:
        xs = self.validated_bits_per_response
        return sum(xs) / len(xs) if xs else 0.0

    def summary(self) -> str:
        return (
            f"=== LLM-validated n (model={self.model}) ===\n"
            f"sample responses            : {self.sample_size}\n"
            f"candidate swaps tested      : {self.candidates_tested}\n"
            f"candidate swaps passed      : {self.candidates_passed}  "
            f"(pass rate {self.pass_rate:.3f})\n"
            f"\n"
            f"                      raw (WordNet)   ->   validated (LLM)\n"
            f"mean slots n/response : {self.raw_mean_n:8.1f}        ->   "
            f"{self.validated_mean_n:8.1f}\n"
            f"mean lower bound bits : {self.raw_mean_bits:8.1f}        ->   "
            f"{self.validated_mean_bits:8.1f}\n"
            f"\n"
            f"Headline: validated n ~= {self.validated_mean_n:.0f} slots "
            f"-> {self.validated_mean_bits:.0f} bits per response."
        )


def validate_slots(
    texts: List[str],
    syns,
    phi,
    llm,
    model_name: str = "?",
    verbose: bool = False,
    max_cand_per_slot: int = 4,
    max_slots_per_response: int = 40,
) -> ValidationResult:
    """Validate slots, capping LLM-call volume so runs finish in reasonable time.

    WordNet offers many (often dozens of) synonyms per word, most invalid; most
    slots carry 2-6 real options (k-histogram in mcc.slots). We therefore cap the
    candidates queried per slot (`max_cand_per_slot`) and the slots considered per
    response (`max_slots_per_response`). Both caps make the measurement a *lower*
    estimate of validated n (we may miss a valid candidate past the cap), which is
    the honest direction: it cannot inflate the headline number.
    """
    raw_n, val_n, raw_bits, val_bits = [], [], [], []
    raw_slots_total = val_slots_total = 0
    cand_tested = cand_passed = 0

    # cache: (word, cand) -> bool, so repeated pairs aren't re-queried
    cache: Dict[Tuple[str, str], bool] = {}

    for ti, text in enumerate(texts):
        slots = analyze_text(text, syns, phi)
        # cap slots per response (take the highest-k slots first — most capacity)
        slots_sorted = sorted(slots, key=lambda s: s.k, reverse=True)
        slots_used = slots_sorted[:max_slots_per_response]

        raw_n.append(len(slots_used))
        raw_bits.append(float(sum(math.log2(s.k) for s in slots_used)))
        raw_slots_total += len(slots_used)

        val_this = 0
        bits_this = 0.0
        for s in slots_used:
            sentence = _sentence_of(text, s.position)
            kept = [s.word]
            # cap candidates tested per slot
            cands = [c for c in s.viable if c.lower() != s.word.lower()][:max_cand_per_slot]
            for cand in cands:
                key = (s.word.lower(), cand.lower())
                if key in cache:
                    ok = cache[key]
                else:
                    cand_tested += 1
                    if verbose:
                        print(f"\r  response {ti + 1}/{len(texts)}  "
                              f"swaps tested {cand_tested}  passed {cand_passed}...",
                              end="", file=sys.stderr, flush=True)
                    try:
                        reply = llm.complete(
                            VALIDATE_TMPL.format(word=s.word, cand=cand, sentence=sentence)
                        )
                        ok = _parse_yes(reply)
                    except Exception as e:
                        # a timeout or transient server stall must not kill the
                        # whole run; count this candidate as "not validated"
                        # (conservative -> keeps validated n a lower estimate)
                        # and keep going. Not cached, so a later pass can retry.
                        if verbose:
                            print(f"\n  [warn] swap {s.word}->{cand} failed "
                                  f"({type(e).__name__}); counting as no, continuing",
                                  file=sys.stderr, flush=True)
                        ok = False
                        if ok:  # unreachable; keeps symmetry
                            cand_passed += 1
                        # do NOT cache a failure
                        if ok:
                            kept.append(cand)
                        continue
                    cache[key] = ok
                    if ok:
                        cand_passed += 1
                if ok:
                    kept.append(cand)
            k = len(kept)
            if k >= 2:
                val_this += 1
                bits_this += math.log2(k)
        val_n.append(val_this)
        val_bits.append(bits_this)
        val_slots_total += val_this

    if verbose:
        print(file=sys.stderr)

    return ValidationResult(
        sample_size=len(texts),
        raw_slots_total=raw_slots_total,
        validated_slots_total=val_slots_total,
        candidates_tested=cand_tested,
        candidates_passed=cand_passed,
        raw_n_per_response=raw_n,
        validated_n_per_response=val_n,
        raw_bits_per_response=raw_bits,
        validated_bits_per_response=val_bits,
        model=model_name,
    )


# ----------------------------------- CLI -----------------------------------

def _main(argv: Optional[List[str]] = None) -> int:
    import os
    ap = argparse.ArgumentParser(description="Phase 3 Part C: LLM-validated n.")
    ap.add_argument("corpus", help="corpus JSONL (from mcc.corpus / mcc.harvest)")
    ap.add_argument("--shield-config",
                    default="/home/rishit-nanda/Documents/mcp_secure/config/shield_config.json")
    ap.add_argument("--sample", type=int, default=200,
                    help="number of corpus responses to validate (cost scales with this)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["ollama", "transformers", "mock"], default="ollama")
    ap.add_argument("--model", default="llama3.2:3b",
                    help="Ollama model name (see `ollama list`)")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--codebook", action="store_true",
                    help="validate the curated codebook instead of WordNet (quick smoke test)")
    ap.add_argument("--max-cand-per-slot", type=int, default=4,
                    help="cap candidates queried per slot (WordNet floods; most slots have 2-6 real options)")
    ap.add_argument("--max-slots-per-response", type=int, default=40,
                    help="cap slots considered per response (keeps per-response LLM calls bounded)")
    args = ap.parse_args(argv)

    phi = (PhiS.from_shield_config(args.shield_config)
           if os.path.exists(args.shield_config) else PhiS())
    syns = CodebookSynonyms(default_codebook()) if args.codebook else WordNetSynonyms()

    import random
    texts = [r.text for r in read_jsonl(args.corpus)]
    rng = random.Random(args.seed)
    rng.shuffle(texts)
    texts = texts[: args.sample]

    if args.backend == "ollama":
        from .llm import OllamaLLM
        llm = OllamaLLM(args.model, base_url=args.base_url)
        name = f"ollama:{args.model}"
    elif args.backend == "transformers":
        from .llm import TransformersLLM
        llm = TransformersLLM(args.model)
        name = f"transformers:{args.model}"
    else:
        # mock accepts every candidate -> validated n should reproduce raw WordNet n,
        # which confirms the pipeline is faithful before spending real model time.
        class _AcceptAll:
            def complete(self, prompt: str, system=None) -> str:
                return "yes"
        llm = _AcceptAll()
        name = "mock(accept-all)"

    res = validate_slots(texts, syns, phi, llm, model_name=name, verbose=True,
                         max_cand_per_slot=args.max_cand_per_slot,
                         max_slots_per_response=args.max_slots_per_response)
    print(res.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())