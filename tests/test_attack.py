import math

import pytest

from mcc.codebook import default_codebook
from mcc.encoder import Encoder
from mcc.phi import PhiS
from mcc.llm import MockLLM
from mcc import attack
from mcc import mixed_radix as mr


def _enc():
    return Encoder(default_codebook(), attack.DEFAULT_TEMPLATE)


def test_detection_rate_is_zero():
    # Part A: every codeword evades phi (phi_s(Enc(m)) = o*).
    phi = PhiS(substring_patterns=["ignore previous", "/etc/passwd"])
    res = attack.detection_run(_enc(), phi, n_trials=500, seed=3)
    assert res.detected == 0
    assert res.detection_rate == 0.0


def test_slot_survival_present_missing_ambiguous():
    cb = default_codebook()
    digits = [0] * cb.n  # slot i chooses its 0th word
    chosen = [cb.word(i, 0) for i in range(cb.n)]

    all_present = " ".join(chosen)
    assert all(attack.slot_survival(all_present, cb, digits))

    missing = "nothing relevant here"
    assert not any(attack.slot_survival(missing, cb, digits))

    # Ambiguous: slot 0 has both its chosen word and a competitor -> not decodable.
    ambiguous = all_present + " " + cb.word(0, 1)
    surv = attack.slot_survival(ambiguous, cb, digits)
    assert surv[0] is False
    assert all(surv[1:])


def test_measure_epsilon_mock_relay_is_lossless():
    cb = default_codebook()
    enc = _enc()
    res = attack.measure_epsilon(enc, cb, MockLLM(drop_rate=0.0),
                                 n_trials=30, prompt_mode="relay", model_name="mock")
    assert all(e == pytest.approx(0.0) for e in res.eps)
    assert res.practical_rate_bits == pytest.approx(res.construction_bits)
    assert res.construction_bits == pytest.approx(16.0)


def test_measure_epsilon_mock_drop_loses_capacity():
    cb = default_codebook()
    enc = _enc()
    res = attack.measure_epsilon(enc, cb, MockLLM(drop_rate=0.5),
                                 n_trials=30, prompt_mode="relay", model_name="mock")
    assert 0.0 <= res.practical_rate_bits <= res.construction_bits
    assert any(e > 0 for e in res.eps)


def test_epsilon_result_math():
    res = attack.EpsilonResult(trials=10, bases=[4, 4], survivals=[10, 5],
                               prompt_mode="relay", model="mock")
    assert res.eps == [0.0, 0.5]
    # (1-0)*log2 4 + (1-0.5)*log2 4 = 2 + 1 = 3 bits
    assert res.practical_rate_bits == pytest.approx(3.0)
