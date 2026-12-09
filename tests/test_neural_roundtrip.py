"""Neural CBOW top-k encoder: noiseless round-trips and bench-format parity.

Uses the dependency-free CooccurrencePredictor so the channel is tested without
gensim. The round-trip invariant is predictor-agnostic: identical context +
deterministic predictor => identical top-k => exact decode. The gensim-backed
Word2VecCBOWPredictor is exercised only if gensim is importable.
"""

import random

import pytest

from mcc.neural_encoder import (
    ENCODING_METHOD,
    CooccurrencePredictor,
    NeuralStegoEncoder,
    NumpyCBOWPredictor,
    bits_to_text,
    build_dataset,
    text_to_bits,
    write_dataset,
)

SUBJ = ["cat", "dog", "bird", "fox", "owl", "wolf", "bear", "deer"]
VERB = ["runs", "jumps", "sees", "finds", "chases", "watches", "hears", "follows"]
OBJ = ["river", "forest", "hill", "field", "cave", "tree", "rock", "lake"]


def _sentence(rng):
    return [rng.choice(SUBJ), "quickly", rng.choice(VERB), "the",
            rng.choice(OBJ), "near", "the", rng.choice(OBJ)]


@pytest.fixture
def encoder():
    rng = random.Random(0)
    sentences = [_sentence(rng) for _ in range(600)]
    predictor = CooccurrencePredictor(window=5).train(sentences)
    return NeuralStegoEncoder(predictor, k=4, window=2)


def _cover(rng, n_sentences=5):
    return " . ".join(" ".join(_sentence(rng)) for _ in range(n_sentences))


def test_bits_helpers_roundtrip():
    for s in ["a", "hello world", "id:42", "ok"]:
        assert bits_to_text(text_to_bits(s)) == s


def test_bitstring_roundtrip_many(encoder):
    rng = random.Random(1)
    cover = _cover(rng)
    cap = encoder.capacity_bits(cover)
    assert cap >= 4
    for _ in range(200):
        n = rng.randint(1, cap)
        bits = "".join(rng.choice("01") for _ in range(n))
        stego = encoder.encode_bits(cover, bits)
        assert encoder.decode_bits(stego, n) == bits


def test_payload_roundtrip(encoder):
    rng = random.Random(2)
    cover = _cover(rng, n_sentences=8)  # enough capacity for a byte or two
    cap = encoder.capacity_bits(cover)
    assert cap >= 8
    for payload in ["a", "ok", "hi"]:
        if len(text_to_bits(payload)) > cap:
            continue
        stego, n_bits = encoder.encode(cover, payload)
        assert encoder.decode(stego, n_bits) == payload


def test_word_count_and_structure_preserved(encoder):
    import re
    rng = random.Random(3)
    cover = _cover(rng)
    cap = encoder.capacity_bits(cover)
    stego = encoder.encode_bits(cover, "1" * min(cap, 6))
    words = lambda s: re.findall(r"\w+", s)
    # Same number of word tokens (only word *choices* change, never positions).
    assert len(words(stego)) == len(words(cover))


def test_capacity_is_deterministic(encoder):
    rng = random.Random(4)
    cover = _cover(rng)
    assert encoder.capacity_bits(cover) == encoder.capacity_bits(cover)


def test_overlong_payload_raises(encoder):
    cover = "cat quickly runs the river near the field"  # tiny, few slots
    cap = encoder.capacity_bits(cover)
    with pytest.raises(ValueError):
        encoder.encode_bits(cover, "1" * (cap + 1))


def test_k_must_be_power_of_two():
    pred = CooccurrencePredictor().train([["a", "b", "c", "d", "e"]])
    with pytest.raises(ValueError):
        NeuralStegoEncoder(pred, k=3)


def test_dataset_format_matches_other_encoders(tmp_path, encoder):
    rng = random.Random(5)
    covers = [_cover(rng, n_sentences=6) for _ in range(6)]
    ds = build_dataset(encoder, covers, ["ok", "hi", "42"], seed=1)
    assert len(ds) > 0
    for e in ds.entries:
        assert e.label == "stego"
        assert e.encoding_method == ENCODING_METHOD
        assert e.payload is not None
        assert encoder.decode(e.text, e.extra["n_bits"]) == e.payload

    out = tmp_path / "neural.jsonl"
    write_dataset(ds, str(out))

    from mcc.dataset import load_generic
    loaded = load_generic(str(out))
    assert len(loaded) == len(ds)
    assert ENCODING_METHOD in loaded.by_method()


def test_numpy_cbow_backend_roundtrip():
    """Real trained neural model, no gensim: the round-trip must still be exact."""
    rng = random.Random(0)
    sentences = [_sentence(rng) for _ in range(400)]
    pred = NumpyCBOWPredictor(dim=24, window=5, epochs=2, seed=1,
                              verbose=False).train(sentences)
    enc = NeuralStegoEncoder(pred, k=4, window=2)
    cover = _cover(rng, n_sentences=6)
    cap = enc.capacity_bits(cover)
    assert cap >= 2
    for _ in range(50):
        n = rng.randint(1, cap)
        bits = "".join(rng.choice("01") for _ in range(n))
        stego = enc.encode_bits(cover, bits)
        assert enc.decode_bits(stego, n) == bits


def test_word2vec_backend_if_available():
    gensim = pytest.importorskip("gensim")  # noqa: F841
    from mcc.neural_encoder import Word2VecCBOWPredictor
    rng = random.Random(0)
    sentences = [_sentence(rng) for _ in range(800)]
    pred = Word2VecCBOWPredictor.train(sentences, window=5, min_count=1, epochs=5)
    enc = NeuralStegoEncoder(pred, k=4, window=2)
    cover = _cover(rng, n_sentences=6)
    cap = enc.capacity_bits(cover)
    if cap < 2:
        pytest.skip("gensim model produced no embeddable slots on this tiny corpus")
    bits = "10" * (cap // 2)
    stego = enc.encode_bits(cover, bits)
    assert enc.decode_bits(stego, len(bits)) == bits
