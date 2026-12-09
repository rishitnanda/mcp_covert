"""Phase 4 deliverable: encoder + decoder pass noiseless round-trips at the
capacity predicted by Theorem 2 (sum_i log2 k_i)."""

import math
import random

import pytest

from mcc.codebook import Codebook, default_codebook
from mcc.encoder import Encoder
from mcc.decoder import Decoder


def test_example1_codebook_roundtrip_exhaustive():
    # The paper's Example 1 slots, bases (3,3,3), K=27.
    cb = Codebook(slots=[
        ["get", "retrieve", "fetch"],
        ["shows", "displays", "presents"],
        ["large", "significant", "substantial"],
    ])
    template = "{0} the resource; it {1} a {2} value."
    enc, dec = Encoder(cb, template), Decoder(cb, template)

    assert enc.capacity_bits == pytest.approx(math.log2(27))
    assert enc.size == 27

    # m=19 -> (retrieve, shows, substantial) per the paper.
    assert enc.encode(19) == "retrieve the resource; it shows a substantial value."

    for m in range(cb.size()):
        assert dec.decode(enc.encode(m)) == m


def test_default_codebook_capacity_and_sampled_roundtrip():
    cb = default_codebook()
    # 8 slots, k=4 each -> 16 bits, K = 4^8 = 65536.
    assert cb.capacity_bits() == pytest.approx(16.0)
    assert cb.size() == 65536

    template = ("Tried to {0} the {7}; the log {1} {5} activity and no {4}. "
                "A {2} number was {3} and {6} handled.")
    enc, dec = Encoder(cb, template), Decoder(cb, template)

    rng = random.Random(1234)
    payloads = {0, cb.size() - 1} | {rng.randrange(cb.size()) for _ in range(500)}
    for m in payloads:
        assert dec.decode(enc.encode(m)) == m


def test_encode_decode_bits_width():
    cb = default_codebook()
    template = ("Tried to {0} the {7}; the log {1} {5} activity and no {4}. "
                "A {2} number was {3} and {6} handled.")
    enc, dec = Encoder(cb, template), Decoder(cb, template)
    bits = "1010110010100101"  # 16 bits, fits exactly
    text = enc.encode_bits(bits)
    assert dec.decode_bits(text, width=16) == bits


def test_template_validation_rejects_bad_slot_set():
    cb = default_codebook()
    with pytest.raises(ValueError):
        Encoder(cb, "{0} {1} only")  # missing slots 2..7
