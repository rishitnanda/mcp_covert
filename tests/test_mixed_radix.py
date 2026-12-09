import math

import pytest

from mcc import mixed_radix as mr


def test_capacity_and_size():
    assert mr.codebook_size([3, 3, 3]) == 27
    assert mr.codebook_size([4] * 30) == 4 ** 30
    assert mr.capacity_bits([3, 3, 3]) == pytest.approx(math.log2(27))
    assert mr.capacity_bits([4] * 30) == pytest.approx(60.0)
    assert mr.capacity_bits([2] * 30) == pytest.approx(30.0)


def test_example1_from_paper():
    # Paper Example 1: m=19 over bases (3,3,3) -> digits (1,0,2).
    digits = mr.to_digits(19, [3, 3, 3])
    assert digits == [1, 0, 2]
    assert mr.from_digits([1, 0, 2], [3, 3, 3]) == 19


def test_roundtrip_exhaustive_small():
    bases = [3, 4, 2, 5]
    K = mr.codebook_size(bases)
    for m in range(K):
        assert mr.from_digits(mr.to_digits(m, bases), bases) == m


def test_out_of_range():
    with pytest.raises(ValueError):
        mr.to_digits(27, [3, 3, 3])
    with pytest.raises(ValueError):
        mr.validate_bases([1, 2])
