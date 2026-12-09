import pytest

from mcc.codebook import default_codebook
from mcc.encoder import Encoder
from mcc.decoder import Decoder
from mcc.attack import DEFAULT_TEMPLATE
from mcc import mitigation as mit


def test_normalizer_collapses_synonyms_to_canonical():
    cb = default_codebook()
    norm = mit.SynonymNormalizer(cb)
    # slot 0 canonical = "get"; slot 7 = [file, document, record, item], canonical "file".
    assert norm.normalize("fetch the document") == "get the file"
    assert norm.normalize("RETRIEVE a record") == "get a file"


def test_synonym_channel_collapses_to_zero():
    cb = default_codebook()
    enc, dec = Encoder(cb, DEFAULT_TEMPLATE), Decoder(cb, DEFAULT_TEMPLATE)
    norm = mit.SynonymNormalizer(cb)
    after = mit.measure_synonym_collapse(enc, dec, norm, cb, n_trials=200)
    assert after == pytest.approx(0.0)  # all payloads collapse to one


def test_whitespace_channel_roundtrip():
    text = "one two three four five"
    bits = "1010"
    assert mit.whitespace_decode(mit.whitespace_encode(bits, text), width=4) == bits


def test_whitespace_survives_synonym_normalization():
    cb = default_codebook()
    norm = mit.SynonymNormalizer(cb)
    residual = mit.measure_residual_whitespace(Encoder(cb, DEFAULT_TEMPLATE).encode(0),
                                               norm, n_trials=100)
    assert residual > 0  # Theorem 3: narrows but does not close


def test_run_mitigation_narrows_not_closes():
    cb = default_codebook()
    enc, dec = Encoder(cb, DEFAULT_TEMPLATE), Decoder(cb, DEFAULT_TEMPLATE)
    res = mit.run_mitigation(enc, dec, cb, n_trials=200)
    assert res.synonym_bits_before == pytest.approx(16.0)
    assert res.synonym_bits_after == pytest.approx(0.0)
    assert res.residual_bits > 0
