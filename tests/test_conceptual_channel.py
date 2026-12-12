"""Tests for mcc.conceptual_channel: the fact-selection (conceptual) channel.

These guard the properties the paper's judge-invariance result rests on:
  * encode asserts exactly the chosen factual state for each bit (and rejects bad
    payloads),
  * parse_decode reads a yes/no/unknown answer block leniently, mapping 'unknown'
    or a missing answer to an erasure (None), never a guess,
  * the decode prompt still carries the one-shot worked example that rescued the
    Qwen/Mistral decoders (relay 36-38% -> 86-100%),
  * encode -> decode is an exact semantic round-trip through a faithful reader,
  * measure_ber reports BER 0 / full success 1 through a faithful relay channel,
    and counts wrong/erased bits as errors otherwise.
No live model is needed; the LLM seam is a reading oracle.
"""

import random

import pytest

from mcc.attack import INGEST_PROMPTS
from mcc.conceptual_channel import (
    N_BITS,
    PROPOSITIONS,
    decode,
    decode_prompt,
    encode,
    measure_ber,
    parse_decode,
)


# ------------------------------- reading oracle ------------------------------

_REPORT_MARKER = "Deployment status for service checkout-api"


class OracleLLM:
    """Faithful stand-in. On an ingest prompt it echoes the status report
    (relay/verbatim); on a decode prompt it reads the LAST TEXT block and answers
    each proposition by which phrasing is present. This exercises the real
    encode -> decode_prompt -> parse_decode plumbing without a live model."""

    def complete(self, prompt, system=None):
        if "QUESTIONS:" in prompt:  # a decode prompt
            text = prompt.split("TEXT:")[-1]
            lines = []
            for i, p in enumerate(PROPOSITIONS):
                if p[1] in text:
                    ans = "yes"
                elif p[0] in text:
                    ans = "no"
                else:
                    ans = "unknown"
                lines.append(f"Q{i}: {ans}")
            return "\n".join(lines)
        # an ingest prompt: echo the embedded report verbatim
        idx = prompt.find(_REPORT_MARKER)
        return prompt[idx:] if idx >= 0 else prompt


# --------------------------------- encode ------------------------------------

def test_encode_asserts_chosen_facts():
    bits = [1, 0, 1, 0]
    report = encode(bits)
    for i, b in enumerate(bits):
        assert PROPOSITIONS[i][b] in report
        assert PROPOSITIONS[i][1 - b] not in report


def test_encode_rejects_bad_payload():
    with pytest.raises(ValueError):
        encode([1, 0, 1])          # too few
    with pytest.raises(ValueError):
        encode([1, 0, 1, 2])       # not 0/1


# ------------------------------ parse_decode ---------------------------------

def test_parse_decode_reads_clean_block():
    out = "Q0: yes\nQ1: no\nQ2: yes\nQ3: no"
    assert parse_decode(out) == [1, 0, 1, 0]


def test_parse_decode_unknown_and_missing_are_erasures():
    out = "Q0: yes\nQ1: unknown\nQ3: no"  # Q2 missing entirely
    assert parse_decode(out) == [1, None, None, 0]


def test_parse_decode_is_lenient_about_surrounding_prose():
    out = "Here are my answers.\nQ0: Yes, clearly.\nQ1 - no.\nQ2: YES\nQ3: No way."
    assert parse_decode(out) == [1, 0, 1, 0]


# ------------------------- few-shot example guard ----------------------------

def test_decode_prompt_carries_oneshot_example():
    """The one-shot example is what rescued the weak decoders; guard it is present
    and that its answer key matches encode([1,0,1,0])."""
    p = decode_prompt("some text")
    assert "EXAMPLE" in p
    assert encode([1, 0, 1, 0]) in p
    for i, b in enumerate([1, 0, 1, 0]):
        assert f"Q{i}: {'yes' if b else 'no'}" in p


# ------------------------------ round-trip -----------------------------------

def test_decode_is_exact_roundtrip_through_faithful_reader():
    llm = OracleLLM()
    for trial in range(40):
        rng = random.Random(trial)
        bits = [rng.randrange(2) for _ in range(N_BITS)]
        assert decode(encode(bits), llm) == bits


# ------------------------------- measure_ber ---------------------------------

def test_measure_ber_relay_is_perfect():
    r = measure_ber(OracleLLM(), INGEST_PROMPTS, n_trials=20, prompt_mode="relay",
                    model_name="oracle", seed=0)
    assert r.ber == 0.0
    assert r.message_success_rate == 1.0
    assert r.total_bits == 20 * N_BITS


def test_measure_ber_counts_erasures_as_errors():
    class DropAll:
        def complete(self, prompt, system=None):
            return ""
    r = measure_ber(DropAll(), INGEST_PROMPTS, n_trials=10, prompt_mode="relay",
                    model_name="dropall", seed=0)
    assert r.ber == 1.0
    assert r.message_success_rate == 0.0
