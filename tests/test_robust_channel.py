"""Tests for mcc.robust_channel: the position-independent, repetition-coded decoder.

These guard the properties the paper's BER results rest on:
  * encode/decode is an exact round-trip with no noise (correctness),
  * the position-independent scan recovers bits regardless of where they land,
  * majority vote recovers a bit even when some physical repeats are erased,
  * a slot made ambiguous (both candidates present) is read as an erasure, not a guess,
  * measure_ber reports BER 0 / full success 1 through a faithful (relay) channel.
No live model is needed; the LLM seam is mocked.
"""

import random
import re

import pytest

from mcc.attack import INGEST_PROMPTS
from mcc.llm import MockLLM
from mcc.robust_channel import (
    N_PHYSICAL,
    RobustChannel,
    baseline_channel,
    robust_channel,
    mapping_for,
    measure_ber,
)


# --------------------------- construction / mapping ---------------------------

def test_mapping_requires_full_physical_budget():
    with pytest.raises(ValueError):
        mapping_for(5, 3)  # 5*3 = 15 != 12


def test_factories_have_expected_shape():
    assert baseline_channel().n_logical == N_PHYSICAL
    assert baseline_channel().repeats == 1
    r3 = robust_channel(3)
    assert r3.n_logical == 4 and r3.repeats == 3
    r6 = robust_channel(6)
    assert r6.n_logical == 2 and r6.repeats == 6


# ------------------------------- correctness ---------------------------------

@pytest.mark.parametrize("make", [baseline_channel, lambda: robust_channel(3),
                                  lambda: robust_channel(6)])
def test_noiseless_roundtrip(make):
    ch = make()
    for trial in range(50):
        rng = random.Random(trial)
        bits = [rng.randrange(2) for _ in range(ch.n_logical)]
        assert ch.decode(ch.encode(bits)) == bits


def test_encode_rejects_bad_payload():
    ch = robust_channel(3)
    with pytest.raises(ValueError):
        ch.encode([0, 1, 0])          # too few bits
    with pytest.raises(ValueError):
        ch.encode([0, 1, 2, 0])       # not 0/1


# -------------------------- position independence ----------------------------

def test_decode_is_position_independent():
    """Shuffling the words in the output must not change the decode: the scan
    does not depend on template position."""
    ch = robust_channel(3)
    bits = [1, 0, 1, 0]
    text = ch.encode(bits)
    words = text.split()
    random.Random(0).shuffle(words)
    assert ch.decode(" ".join(words)) == bits


# ------------------------------ majority vote --------------------------------

def test_majority_vote_survives_one_erased_repeat():
    """With 3 repeats, deleting one physical occurrence of each logical bit still
    leaves a 2-vote majority, so every bit is recovered."""
    ch = robust_channel(3)
    bits = [1, 0, 1, 1]
    text = ch.encode(bits)
    # delete the first physical slot's chosen word (one repeat of logical bit 0..3)
    # by removing attempt-1 words; mapping is i % n_logical, so physical 0..3 are the
    # first repeat of logical 0..3.
    for i in range(4):
        word = ch.codebook.word(i, bits[i])
        text = re.sub(rf"\b{re.escape(word)}\b", "", text, count=1)
    assert ch.decode(text) == bits


def test_total_erasure_of_a_bit_is_none_not_a_guess():
    ch = robust_channel(3)
    bits = [0, 0, 0, 0]
    text = ch.encode(bits)
    # wipe every physical repeat of logical bit 0 (physical slots 0, 4, 8)
    for i in (0, 4, 8):
        word = ch.codebook.word(i, bits[0])
        text = re.sub(rf"\b{re.escape(word)}\b", "", text)
    decoded = ch.decode(text)
    assert decoded[0] is None
    # the other bits are untouched
    assert decoded[1:] == bits[1:]


def test_ambiguous_slot_counts_as_erasure():
    """If both candidate words for a physical slot appear, that slot is unreadable.
    With only one repeat (baseline) that makes the logical bit an erasure."""
    ch = baseline_channel()
    bits = [0] * N_PHYSICAL
    text = ch.encode(bits)
    # inject the OTHER candidate for physical slot 0 so both are present
    other = ch.codebook.word(0, 1)
    text = text + f" {other}"
    assert ch.decode(text)[0] is None


# ------------------------------- measure_ber ---------------------------------

def test_measure_ber_relay_is_perfect():
    ch = robust_channel(3)
    llm = MockLLM(drop_rate=0.0)  # faithful echo
    r = measure_ber(ch, llm, INGEST_PROMPTS, n_trials=20, prompt_mode="relay",
                    model_name="mock", seed=0)
    assert r.ber == 0.0
    assert r.message_success_rate == 1.0
    assert r.total_bits == 20 * ch.n_logical


def test_measure_ber_counts_erasures_as_errors():
    """A channel that drops everything yields BER 1 and 0 full successes."""
    class DropAll:
        def complete(self, prompt, system=None):
            return ""
    ch = robust_channel(3)
    r = measure_ber(ch, DropAll(), INGEST_PROMPTS, n_trials=10, prompt_mode="answer",
                    model_name="dropall", seed=0)
    assert r.ber == 1.0
    assert r.message_success_rate == 0.0
