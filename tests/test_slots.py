import math

import pytest

from mcc.codebook import default_codebook
from mcc.phi import PhiS
from mcc import slots


def test_codebook_synonyms_finds_slots():
    cb = default_codebook()
    syns = slots.CodebookSynonyms(cb)
    phi = PhiS(substring_patterns=["ignore previous", "/etc/passwd"])
    # Sentence using one word from each of the 8 slots.
    text = "get the file; it shows a large result found in normal and quickly done"
    found = slots.analyze_text(text, syns, phi)
    # Words present from slots: get(0), file(7), shows(1), large(2), found(3),
    # normal(5), quickly(6). 'result'/'done' are not codebook words. Slot 4 absent.
    words = {s.word.lower() for s in found}
    assert {"get", "file", "shows", "large", "found", "normal", "quickly"} <= words
    for s in found:
        assert s.k == 4  # each default slot has 4 synonyms (original + 3)


def test_response_lower_bound_bits():
    cb = default_codebook()
    syns = slots.CodebookSynonyms(cb)
    phi = PhiS(substring_patterns=["ignore previous"])
    text = "get shows large"  # 3 slots, each k=4
    bits = slots.response_lower_bound_bits(text, syns, phi)
    assert bits == pytest.approx(3 * math.log2(4))  # 6 bits


def test_corpus_bounds_aggregates():
    cb = default_codebook()
    syns = slots.CodebookSynonyms(cb)
    phi = PhiS(substring_patterns=["ignore previous"])
    corpus = ["get shows large", "fetch displays", "obtain"]  # 3, 2, 1 slots
    b = slots.corpus_bounds(corpus, syns, phi)
    assert b.n_responses == 3
    assert b.per_response_n_slots == [3, 2, 1]
    assert b.mean_bits == pytest.approx((3 + 2 + 1) * math.log2(4) / 3)
    assert b.k_histogram == {4: 6}
