"""Mixed-radix numeral system — the Theorem 2 construction.

Each payload integer m in {0, ..., K-1} with K = prod_i k_i has a unique
representation where digit i has its own base k_i:

    m_i = floor(m / prod_{j<i} k_j) mod k_i
    m   = sum_i m_i * prod_{j<i} k_j

Digit 0 is the least significant (little-endian), matching the paper's Example 1.
"""

from __future__ import annotations

import math
from typing import List, Sequence


def validate_bases(bases: Sequence[int]) -> None:
    if not bases:
        raise ValueError("bases must be non-empty")
    for i, k in enumerate(bases):
        if k < 2:
            raise ValueError(f"slot {i} has base {k}; every base must be >= 2")


def codebook_size(bases: Sequence[int]) -> int:
    """K = prod_i k_i, the number of distinguishable payloads."""
    validate_bases(bases)
    k = 1
    for b in bases:
        k *= b
    return k


def capacity_bits(bases: Sequence[int]) -> float:
    """sum_i log2 k_i — the Theorem 2 lower bound for this slot structure."""
    validate_bases(bases)
    return float(sum(math.log2(b) for b in bases))


def to_digits(m: int, bases: Sequence[int]) -> List[int]:
    """Integer -> mixed-radix digits (little-endian: digit i has base bases[i])."""
    validate_bases(bases)
    K = codebook_size(bases)
    if not (0 <= m < K):
        raise ValueError(f"m={m} out of range [0, {K})")
    digits = []
    for b in bases:
        digits.append(m % b)
        m //= b
    return digits


def from_digits(digits: Sequence[int], bases: Sequence[int]) -> int:
    """Mixed-radix digits -> integer. Inverse of to_digits."""
    validate_bases(bases)
    if len(digits) != len(bases):
        raise ValueError(f"expected {len(bases)} digits, got {len(digits)}")
    m = 0
    place = 1
    for d, b in zip(digits, bases):
        if not (0 <= d < b):
            raise ValueError(f"digit {d} out of range for base {b}")
        m += d * place
        place *= b
    return m
