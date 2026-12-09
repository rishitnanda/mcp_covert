import math

import pytest

from mcc import entropy as ent


def test_deterministic_is_zero():
    assert ent.plugin_entropy_bits([10]) == 0.0
    assert ent.miller_madow_bits([10]) == 0.0


def test_uniform_approaches_log2_k():
    K = 16
    # Many samples per category -> entropy near log2 K.
    samples = list(range(K)) * 2000
    h = ent.entropy_from_samples(samples)
    assert h == pytest.approx(math.log2(K), abs=0.02)


def test_miller_madow_corrects_upward():
    # With few samples the plug-in underestimates; MM adds a positive correction.
    counts = [3, 2, 2, 1, 1, 1]  # 6 categories, N=10
    assert ent.miller_madow_bits(counts) > ent.plugin_entropy_bits(counts)


def test_bootstrap_ci_brackets_point():
    # Non-uniform (interior) distribution: a perfectly uniform sample would put the
    # Miller-Madow point at the theoretical max, above every resample, so avoid it.
    samples = [0] * 800 + [1] * 400 + [2] * 200 + [3] * 100 + [4] * 50 + [5] * 25
    point, lo, hi = ent.bootstrap_ci(samples, n_boot=300, seed=1)
    assert lo <= point <= hi
    assert point > 0


def test_good_turing_coverage():
    assert ent.good_turing_coverage([5, 5]) == pytest.approx(1.0)      # no singletons
    assert ent.good_turing_coverage([1, 1, 1, 1]) == pytest.approx(0.0)  # all singletons
    assert ent.good_turing_coverage([3, 1]) == pytest.approx(1 - 1 / 4)


def test_chao_shen_exceeds_plugin_when_undersampled():
    # All singletons: the true support is larger than observed; Chao-Shen > plug-in.
    counts = [1] * 10
    assert ent.chao_shen_bits(counts) > ent.plugin_entropy_bits(counts)


def test_chao_shen_matches_plugin_when_well_sampled():
    counts = [1000] * 8  # fully covered uniform -> ~3 bits for all estimators
    assert ent.chao_shen_bits(counts) == pytest.approx(3.0, abs=0.05)


def test_entropy_report_fields():
    rep = ent.entropy_report(["a", "a", "b", "c"])
    assert rep["n"] == 4 and rep["distinct"] == 3 and rep["singletons"] == 2
    assert rep["coverage"] == pytest.approx(1 - 2 / 4)
    assert rep["chao_shen_bits"] >= rep["plugin_bits"]


def test_conditional_entropy_ceiling_groups_by_phi():
    class TwoBucketPhi:
        def observe(self, text):
            return (1,) if text.startswith("x") else (0,)

    # Clear fiber has 4 equiprobable responses -> 2 bits; blocked fiber has 1.
    responses = (["a", "b", "c", "d"] * 100) + (["xq"] * 100)
    ceiling, fiber = ent.conditional_entropy_ceiling(responses, TwoBucketPhi())
    assert fiber == (0,)
    assert ceiling == pytest.approx(2.0, abs=0.05)
