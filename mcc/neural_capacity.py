"""Per-domain capacity of the neural (CBOW top-k) encoder.

Companion to `mcc.capacity_pilot` (which measures the synonym and whitespace
encoders). The neural encoder's capacity is *structural but vocabulary-gated*:

    capacity_bits(cover) = len(_select_slots(cover)) * log2(k)

A position becomes a slot only when (a) it has >= `window` anchors each side with a
gap of >= window+1 to the previous slot, AND (b) every context word is in the
predictor's vocabulary and the predictor yields >= k candidates. So unlike the
synonym channel it needs **no LLM judge and no GPU** — it is deterministic — but it
*does* depend on the trained predictor's vocabulary, so we train the identical
NumpyCBOWPredictor that `mcc.build_benchmark` uses to generate the shipped neural
rows, making the reported capacity consistent with the dataset.

Usage:
    python -m mcc.neural_capacity data/corpus_pilot.jsonl \
        --sample-per-domain 200 --seed 0 \
        --merge data/benchmark/cell_weights_Qwen2.5-7B-Instruct.json \
                data/benchmark/cell_weights_Mistral-7B-Instruct-v0.2.json \
                data/benchmark/cell_weights_Llama-3.1-8B-Instruct.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from typing import Dict, List

from .build_benchmark import _load_covers_by_domain
from .neural_encoder import (
    NeuralStegoEncoder,
    NumpyCBOWPredictor,
    corpus_sentences,
)

# Match mcc.build_benchmark._Neural exactly so capacity tracks the shipped rows.
_K = 4
_WINDOW = 2
_DIM = 32
_EPOCHS = 3
_TRAIN_CAP = 2000          # covers[:2000] for training, as in build
_MAX_SENTENCES = 20000     # keep the pure-Python SGNS loop fast


def measure(corpus: str, sample_per_domain: int, seed: int,
            max_words: int = 2000) -> Dict[str, float]:
    by_dom = _load_covers_by_domain(corpus, cap=sample_per_domain,
                                    max_words=max_words, seed=seed)
    # Train one predictor on all domains' covers (same recipe as the benchmark).
    all_covers: List[str] = [t for rows in by_dom.values() for (t, _sid) in rows]
    sents = corpus_sentences(all_covers[:_TRAIN_CAP], max_sentences=_MAX_SENTENCES)
    pred = NumpyCBOWPredictor(window=_WINDOW, dim=_DIM, epochs=_EPOCHS, seed=seed)
    pred.train(sents)
    enc = NeuralStegoEncoder(pred, k=_K, window=_WINDOW)

    out: Dict[str, float] = {}
    print(f"neural capacity  corpus={corpus}  k={_K} ({enc.bits_per_slot} bit/slot)"
          f"  sample/domain={sample_per_domain}")
    print(f"{'domain':<14} {'n':>4} {'mean slots':>11} {'neural bits':>12}")
    for dom in sorted(by_dom):
        caps = [enc.capacity_bits(t) for (t, _sid) in by_dom[dom]]
        mean_bits = statistics.mean(caps) if caps else 0.0
        mean_slots = mean_bits / enc.bits_per_slot if enc.bits_per_slot else 0.0
        out[dom] = mean_bits
        print(f"{dom:<14} {len(caps):>4} {mean_slots:>11.1f} {mean_bits:>12.2f}")
    return out


def _merge_into(path: str, neural: Dict[str, float]) -> None:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    d["neural"] = dict(neural)
    d["neural"]["_note"] = (
        "per-domain mean capacity in bits (CBOW top-k, k=4, 2 bit/slot); "
        "deterministic, vocabulary-gated, no judge — measured by mcc.neural_capacity")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2)
    print(f"merged neural capacities -> {path}")


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus")
    ap.add_argument("--sample-per-domain", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write the raw per-domain dict as JSON")
    ap.add_argument("--merge", nargs="*", default=[],
                    help="cell_weights*.json files to splice the neural block into")
    args = ap.parse_args()

    neural = measure(args.corpus, args.sample_per_domain, args.seed, args.max_words)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"neural": neural}, fh, indent=2)
        print(f"wrote -> {args.out}")
    for p in args.merge:
        _merge_into(p, neural)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
