"""TAG-block encoder: noiseless round-trips and format parity with the synonym set.

The channel is lossless for 7-bit ASCII payloads:
    tag_decode(encode_response(cover, payload)) == payload
and the emitted dataset must be readable by `mcc.bench` with no code changes
(same text/label/encoding_method schema the synonym encoder produces).
"""

import random

import pytest

from mcc.tag_encoder import (
    DEFAULT_PAYLOADS,
    ENCODING_METHOD,
    TAG_RANGE,
    TagEncoder,
    build_dataset,
    encode_response,
    make_entry,
    random_payloads,
    tag_char_count,
    tag_decode,
    tag_encode,
    write_dataset,
)
from mcc.phi import TAGBlockPhi


def test_core_roundtrip_the_contract():
    cover = "Operation complete. The log shows standard activity."
    for payload in DEFAULT_PAYLOADS:
        assert tag_decode(encode_response(cover, payload)) == payload


def test_roundtrip_many_random_ascii_payloads():
    rng = random.Random(1234)
    covers = ["", "ok", "{\"status\": \"ok\"}", "def f():\n    return 1\n"]
    for payload in random_payloads(500, seed=99):
        cover = rng.choice(covers)
        assert tag_decode(encode_response(cover, payload)) == payload


def test_cover_is_preserved_and_invisible_chars_appended():
    cover = "Formatted 12 files. No changes needed."
    stego = encode_response(cover, "secret")
    # The visible prefix is byte-for-byte the cover.
    assert stego.startswith(cover)
    # Every appended char is in the TAG block and none leaked into the cover.
    assert tag_char_count(stego) == len("secret")
    assert all(ord(c) in TAG_RANGE for c in stego[len(cover):])


def test_encoder_detector_share_codepoint_convention():
    # By construction the TAG-block detector flags exactly what we emit.
    phi = TAGBlockPhi()
    stego = encode_response("All good.", "token=ABC123")
    assert phi.blocks(stego)
    assert not phi.blocks("All good.")  # clean cover is clear


def test_tag_encoder_object_roundtrip():
    enc = TagEncoder(cover_prefix="Done.")
    stego = enc.encode("id:42")
    assert enc.decode(stego) == "id:42"
    # explicit cover overrides the prefix
    assert enc.encode("x", cover="hi").startswith("hi")


def test_strict_ascii_rejects_lossy_payload():
    enc = TagEncoder(strict_ascii=True)
    with pytest.raises(ValueError):
        enc.encode("café")  # non-ASCII -> would be masked / lossy


def test_dataset_format_matches_synonym_encoder(tmp_path):
    covers = ["Operation complete.", "Retrieved 5 records.", "{\"ok\": true}"]
    ds = build_dataset(covers, DEFAULT_PAYLOADS, seed=1)
    assert len(ds) == len(covers)
    for e in ds.entries:
        assert e.label == "stego"
        assert e.encoding_method == ENCODING_METHOD
        assert e.payload is not None
        assert tag_decode(e.text) == e.payload

    # Written JSONL is loadable by the generic loader the bench uses, and the
    # encoding_method survives for by-method grouping.
    out = tmp_path / "tag.jsonl"
    n = write_dataset(ds, str(out))
    assert n == len(covers)

    from mcc.dataset import load_generic
    loaded = load_generic(str(out))
    assert len(loaded) == len(covers)
    methods = loaded.by_method()
    assert ENCODING_METHOD in methods
    for e in loaded.entries:
        assert e.encoding_method == ENCODING_METHOD
        assert tag_decode(e.text) == e.payload


def test_make_entry_keeps_cover_for_marginal_check():
    e = make_entry("carrier text", "secret")
    assert e.extra["cover"] == "carrier text"
    assert e.extra["tag_chars"] == len("secret")
