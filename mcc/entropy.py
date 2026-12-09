"""Entropy estimation for the Theorem 4 ceiling  C <= H(rho | phi(rho)).

Naive plug-in entropy underestimates with finite samples, so Miller-Madow bias
correction is the default (plan Phase 3). H(rho | phi(rho)) is estimated per the
paper: group corpus responses by their phi value, estimate entropy within each
fiber, and take the max over fibers (the dominant all-clear fiber o* = 0 usually
attains it). A bootstrap gives a confidence interval.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Dict, Hashable, List, Sequence, Tuple

import numpy as np

_LN2 = math.log(2.0)


def plugin_entropy_bits(counts: Sequence[int]) -> float:
    """Naive maximum-likelihood (plug-in) entropy in bits."""
    n = sum(counts)
    if n == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / n
            h -= p * math.log2(p)
    return h


def miller_madow_bits(counts: Sequence[int]) -> float:
    """Miller-Madow bias-corrected entropy in bits.

    H_MM = H_plugin + (K_obs - 1) / (2 N),  the correction computed in nats then
    converted to bits. K_obs is the number of observed categories.
    """
    n = sum(counts)
    if n == 0:
        return 0.0
    k_obs = sum(1 for c in counts if c > 0)
    correction_nats = (k_obs - 1) / (2.0 * n)
    return plugin_entropy_bits(counts) + correction_nats / _LN2


def good_turing_coverage(counts: Sequence[int]) -> float:
    """Good-Turing sample coverage: 1 - f1/N, the estimated probability mass of
    *seen* categories. Near 0 means almost every response is a singleton, i.e. the
    distribution is massively undersampled and entropy is not finitely estimable."""
    n = sum(counts)
    if n == 0:
        return 0.0
    f1 = sum(1 for c in counts if c == 1)
    return 1.0 - f1 / n


def chao_shen_bits(counts: Sequence[int]) -> float:
    """Chao-Shen coverage-corrected entropy (bits).

    A Horvitz-Thompson estimator that reweights by coverage to account for unseen
    categories; unlike plug-in/MM it *grows* toward the truth under heavy
    undersampling instead of saturating at log2(sample size)."""
    n = sum(counts)
    if n == 0:
        return 0.0
    f1 = sum(1 for c in counts if c == 1)
    if f1 == n:
        f1 = n - 1  # avoid zero coverage when every category is a singleton
    cov = 1.0 - f1 / n
    if cov <= 0:
        cov = 1.0 / n
    h = 0.0
    for x in counts:
        if x <= 0:
            continue
        pa = cov * (x / n)
        denom = 1.0 - (1.0 - pa) ** n
        if denom <= 0:
            continue
        h -= (pa * math.log(pa)) / denom
    return h / _LN2


def entropy_report(samples: Sequence[Hashable]) -> dict:
    """All estimators plus the diagnostics that reveal undersampling."""
    counts = list(Counter(samples).values())
    return {
        "n": sum(counts),
        "distinct": len(counts),
        "singletons": sum(1 for c in counts if c == 1),
        "coverage": good_turing_coverage(counts),
        "plugin_bits": plugin_entropy_bits(counts),
        "mm_bits": miller_madow_bits(counts),
        "chao_shen_bits": chao_shen_bits(counts),
    }


def entropy_from_samples(
    samples: Sequence[Hashable],
    estimator: Callable[[Sequence[int]], float] = miller_madow_bits,
) -> float:
    counts = list(Counter(samples).values())
    return estimator(counts)


def bootstrap_ci(
    samples: Sequence[Hashable],
    estimator: Callable[[Sequence[int]], float] = miller_madow_bits,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """(point, lo, hi) for the entropy estimate via nonparametric bootstrap."""
    samples = list(samples)
    point = entropy_from_samples(samples, estimator)
    if len(samples) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    arr = np.arange(len(samples))
    idx_to_val = {i: s for i, s in enumerate(samples)}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(arr, size=len(samples), replace=True)
        boots[b] = entropy_from_samples([idx_to_val[i] for i in pick], estimator)
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return point, lo, hi


def fiber_entropies(
    responses: Sequence[str],
    phi,
    estimator: Callable[[Sequence[int]], float] = miller_madow_bits,
) -> Dict[Tuple[int, ...], Tuple[int, float]]:
    """For each phi-observation present in the corpus, (fiber size, entropy bits).

    Entropy is over distinct response texts within the fiber -- the genuine
    variability the proxy cannot see.
    """
    groups: Dict[Tuple[int, ...], List[str]] = {}
    for r in responses:
        groups.setdefault(tuple(phi.observe(r)), []).append(r)
    out: Dict[Tuple[int, ...], Tuple[int, float]] = {}
    for obs, texts in groups.items():
        out[obs] = (len(texts), entropy_from_samples(texts, estimator))
    return out


def conditional_entropy_ceiling(
    responses: Sequence[str],
    phi,
    estimator: Callable[[Sequence[int]], float] = miller_madow_bits,
) -> Tuple[float, Tuple[int, ...]]:
    """max over fibers of H(rho | phi = o): the Theorem 4 ceiling, and the fiber."""
    fibers = fiber_entropies(responses, phi, estimator)
    if not fibers:
        return 0.0, tuple()
    best_obs = max(fibers, key=lambda o: fibers[o][1])
    return fibers[best_obs][1], best_obs


def _main(argv=None) -> int:
    """Phase 3 ceiling measurement H(rho | phi(rho)) on a corpus JSONL."""
    import argparse
    import os
    from .corpus import read_jsonl, texts_of
    from .phi import PhiS

    ap = argparse.ArgumentParser(description="Estimate H(rho | phi(rho)) ceiling.")
    ap.add_argument("corpus", help="corpus JSONL (from mcc.corpus)")
    ap.add_argument("--shield-config",
                    default="/home/rishit-nanda/Documents/mcp_secure/config/shield_config.json")
    args = ap.parse_args(argv)

    phi = (PhiS.from_shield_config(args.shield_config)
           if os.path.exists(args.shield_config) else PhiS())
    texts = texts_of(read_jsonl(args.corpus))

    # Group by fiber; the ceiling is the max-entropy fiber (usually all-clear o*=0).
    groups: dict = {}
    for t in texts:
        groups.setdefault(tuple(phi.observe(t)), []).append(t)
    if not groups:
        print("empty corpus")
        return 0
    fiber = max(groups, key=lambda o: len(groups[o]))
    rep = entropy_report(groups[fiber])

    print(f"corpus size = {len(texts)};  dominant fiber size = {rep['n']} "
          f"({'all-clear o*=0' if not any(fiber) else fiber})")
    print(f"  distinct responses = {rep['distinct']},  singletons = {rep['singletons']}")
    print(f"  Good-Turing coverage = {rep['coverage']:.4f}")
    print(f"  H(rho|phi) estimates:  plug-in={rep['plugin_bits']:.2f}  "
          f"Miller-Madow={rep['mm_bits']:.2f}  Chao-Shen={rep['chao_shen_bits']:.2f} bits")
    if rep["coverage"] < 0.5:
        print("  NOTE: coverage << 1 -- legitimate responses are almost all unique, so")
        print("        H(rho|phi(rho)) is undersampled. Plug-in/MM saturate near")
        print("        log2(sample size) and are only a LOWER estimate; the true ceiling")
        print("        is far larger. The binding constraint is the construction lower")
        print("        bound, not this (non-binding, very loose) upper bound.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
