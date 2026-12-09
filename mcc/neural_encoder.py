"""Neural steganographic encoder — Word2Vec CBOW top-k (s44196-style).

The third encoder, alongside the Theorem-2 synonym encoder (`encoder.py`) and the
invisible-Unicode TAG encoder (`tag_encoder.py`). Here the payload is written into
*which contextually-plausible word is chosen* at each embeddable position:

  * A CBOW context predictor, given the surrounding words, ranks the vocabulary and
    yields the top-k most plausible fillers for a position.
  * log2(k) bits are encoded by picking candidate index j in {0..k-1}: the word
    written is top-k[j].
  * The decoder recomputes the identical top-k from the identical context and reads
    j back as the rank of the observed word.

Exact round-trip (noiseless) is guaranteed by three invariants:
  1. embeddable positions are chosen with >= `window` anchor words on each side and
     a gap of >= window+1 between slots, so no slot is ever in another slot's
     context window;
  2. anchor words are never modified, so encoder and decoder see identical context;
  3. the predictor is deterministic, so identical context -> identical top-k.
Selection therefore depends only on unchanged anchors, so the decoder reconstructs
the same slots and the same candidate lists from the stego text alone.

Predictors (pluggable):
  * Word2VecCBOWPredictor -- gensim Word2Vec (sg=0) via `predict_output_word`. Needs
    a gensim wheel; gensim has none for Python 3.14 and won't build from source
    there, so prefer NumpyCBOWPredictor on new Pythons.
  * NumpyCBOWPredictor -- a real trained CBOW (negative sampling) in numpy only, no
    gensim and no C build. The recommended neural backend when gensim won't install.
  * CooccurrencePredictor -- a dependency-free (stdlib) co-occurrence stand-in so
    tests/CI and the bench run without any training, following the same "faithful
    stand-in" pattern as embedding.py's MCP-Guard surrogate.

Dataset output matches the other encoders (text / label / encoding_method, plus
payload + cover + bit metadata as provenance), so `mcc.bench` reads a neural
dataset with no code changes -- it is just another encoding_method.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .corpus import read_jsonl
from .dataset import Dataset, DatasetEntry
from .tag_encoder import write_dataset  # shared generic JSONL writer

ENCODING_METHOD = "neural_cbow"

_TOKEN_RE = re.compile(r"\w+|\W+")   # alternating word / non-word tokens
_WORD_RE = re.compile(r"\w+")


# ─────────────────────────── bit helpers ───────────────────────────────────

def text_to_bits(s: str, encoding: str = "utf-8") -> str:
    """Payload string -> MSB-first bitstring (8 bits per byte)."""
    return "".join(f"{b:08b}" for b in s.encode(encoding))


def bits_to_text(bits: str, encoding: str = "utf-8") -> str:
    """Bitstring (length a multiple of 8) -> payload string."""
    if len(bits) % 8:
        raise ValueError("bit length must be a multiple of 8 to decode to text")
    data = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    return data.decode(encoding)


def _tokens_lower(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


# ─────────────────────────── predictors ────────────────────────────────────

class CooccurrencePredictor:
    """Dependency-free CBOW-style predictor: rank candidates by co-occurrence with
    the context words. Deterministic (stable sort), so round-trips reproduce.

    Not a trained neural net -- a faithful stand-in, in the spirit of embedding.py's
    MCP-Guard surrogate, so the channel is testable without gensim. Use
    Word2VecCBOWPredictor for the reported neural results.
    """

    def __init__(self, window: int = 5):
        self.window = window
        self.cooc: Dict[str, Counter] = {}
        self.unigram: Counter = Counter()
        self.vocab: set = set()

    def train(self, sentences: Sequence[Sequence[str]]) -> "CooccurrencePredictor":
        for sent in sentences:
            n = len(sent)
            for i, w in enumerate(sent):
                self.vocab.add(w)
                self.unigram[w] += 1
                c = self.cooc.setdefault(w, Counter())
                lo, hi = max(0, i - self.window), min(n, i + self.window + 1)
                for j in range(lo, hi):
                    if j != i:
                        c[sent[j]] += 1
        return self

    def contains(self, word: str) -> bool:
        return word in self.vocab

    def predict_topk(self, context: Sequence[str], k: int) -> List[str]:
        score: Counter = Counter()
        for cw in context:
            for w, ct in self.cooc.get(cw, {}).items():
                score[w] += ct
        # Deterministic ranking: score desc, then unigram freq desc, then word asc.
        ranked = sorted(score.keys(),
                        key=lambda w: (-score[w], -self.unigram[w], w))
        out: List[str] = []
        seen: set = set()
        for w in ranked:
            if w in seen or not _WORD_RE.fullmatch(w):
                continue
            out.append(w)
            seen.add(w)
            if len(out) >= k:
                break
        return out


class Word2VecCBOWPredictor:
    """CBOW top-k via a gensim Word2Vec model (sg=0), using predict_output_word.

    This is the real neural encoder. Determinism within a run is guaranteed because
    encoder and decoder share one model instance; for reproducible *training* across
    runs, train with workers=1 and a fixed seed.
    """

    def __init__(self, model):
        self.model = model

    @classmethod
    def train(cls, sentences: Sequence[Sequence[str]], *, vector_size: int = 100,
              window: int = 5, min_count: int = 1, negative: int = 5,
              epochs: int = 5, seed: int = 1, workers: int = 1
              ) -> "Word2VecCBOWPredictor":
        from gensim.models import Word2Vec  # type: ignore
        model = Word2Vec(
            sentences=list(sentences), vector_size=vector_size, window=window,
            min_count=min_count, sg=0, hs=0, negative=negative, epochs=epochs,
            seed=seed, workers=workers,
        )
        return cls(model)

    def contains(self, word: str) -> bool:
        return word in self.model.wv

    def predict_topk(self, context: Sequence[str], k: int) -> List[str]:
        ctx = [w for w in context if w in self.model.wv]
        if not ctx:
            return []
        preds = self.model.predict_output_word(ctx, topn=max(k * 4, k)) or []
        out: List[str] = []
        seen: set = set()
        for w, _prob in preds:
            wl = w.lower()
            if wl in seen or not _WORD_RE.fullmatch(wl):
                continue
            out.append(wl)
            seen.add(wl)
            if len(out) >= k:
                break
        return out


class NumpyCBOWPredictor:
    """A real trained CBOW model in numpy only — no gensim, no C build.

    Implements CBOW with negative sampling (SGNS): the input matrix W_in holds
    word embeddings, the output matrix W_out the context-prediction weights, and
    predict_topk scores the vocabulary by <mean context embedding, W_out>, i.e. the
    same CBOW top-k as gensim's predict_output_word. This is the go-to backend when
    gensim has no wheel for your Python (e.g. 3.14) and won't build from source.

    Deterministic given `seed`; single-threaded (numpy), so training reproduces.
    """

    def __init__(self, dim: int = 50, window: int = 5, negative: int = 5,
                 epochs: int = 5, min_count: int = 1, lr: float = 0.025,
                 seed: int = 1, verbose: bool = True):
        self.dim = dim
        self.window = window
        self.negative = negative
        self.epochs = epochs
        self.min_count = min_count
        self.lr0 = lr
        self.seed = seed
        self.verbose = verbose
        self.vocab: Dict[str, int] = {}
        self.inv_vocab: List[str] = []
        self.W_in: Optional[np.ndarray] = None
        self.W_out: Optional[np.ndarray] = None
        self._neg_table: Optional[np.ndarray] = None

    def _build_vocab(self, sentences: Sequence[Sequence[str]]) -> None:
        counts: Counter = Counter()
        for sent in sentences:
            counts.update(sent)
        kept = [(w, c) for w, c in counts.items() if c >= self.min_count]
        kept.sort(key=lambda wc: (-wc[1], wc[0]))  # deterministic order
        self.inv_vocab = [w for w, _ in kept]
        self.vocab = {w: i for i, w in enumerate(self.inv_vocab)}
        # Negative-sampling table ~ unigram^0.75.
        freqs = np.array([c for _, c in kept], dtype=np.float64) ** 0.75
        probs = freqs / freqs.sum()
        table_size = min(1_000_000, max(1000, 20 * len(kept)))
        cum = np.cumsum(probs)
        idx = np.searchsorted(cum, np.linspace(0, 1, table_size, endpoint=False))
        self._neg_table = np.clip(idx, 0, len(kept) - 1).astype(np.int64)

    def train(self, sentences: Sequence[Sequence[str]]) -> "NumpyCBOWPredictor":
        self._build_vocab(sentences)
        V, D = len(self.inv_vocab), self.dim
        rng = np.random.default_rng(self.seed)
        self.W_in = (rng.random((V, D)) - 0.5) / D
        self.W_out = np.zeros((V, D), dtype=np.float64)
        id_sents = [[self.vocab[w] for w in s if w in self.vocab] for s in sentences]

        total_words = sum(len(s) for s in id_sents) or 1
        if self.verbose:
            print(f"  [numpy-cbow] training: vocab={V} sentences={len(id_sents)} "
                  f"words={total_words} dim={D} epochs={self.epochs}", file=sys.stderr)
        done = 0
        next_tick = 20000
        for ep in range(self.epochs):
            for ids in id_sents:
                n = len(ids)
                for i, center in enumerate(ids):
                    lo, hi = max(0, i - self.window), min(n, i + self.window + 1)
                    ctx = [ids[j] for j in range(lo, hi) if j != i]
                    if not ctx:
                        continue
                    lr = self.lr0 * max(1e-4, 1.0 - done / (self.epochs * total_words))
                    done += 1
                    h = self.W_in[ctx].mean(axis=0)
                    negs = rng.choice(self._neg_table, size=self.negative)
                    targets = np.concatenate(([center], negs))
                    labels = np.zeros(len(targets)); labels[0] = 1.0
                    z = 1.0 / (1.0 + np.exp(-np.clip(self.W_out[targets] @ h, -30, 30)))
                    g = lr * (labels - z)                       # (1+neg,)
                    grad_h = g @ self.W_out[targets]            # (D,)
                    self.W_out[targets] += np.outer(g, h)
                    self.W_in[ctx] += grad_h / len(ctx)
                    if self.verbose and done >= next_tick:
                        pct = 100.0 * done / (self.epochs * total_words)
                        print(f"\r  [numpy-cbow] {pct:5.1f}% (epoch {ep + 1}/"
                              f"{self.epochs})", end="", file=sys.stderr, flush=True)
                        next_tick += 20000
        if self.verbose:
            print("\r  [numpy-cbow] training done." + " " * 20, file=sys.stderr)
        return self

    def contains(self, word: str) -> bool:
        return word in self.vocab

    def predict_topk(self, context: Sequence[str], k: int) -> List[str]:
        ids = [self.vocab[w] for w in context if w in self.vocab]
        if not ids or self.W_in is None:
            return []
        h = self.W_in[ids].mean(axis=0)
        scores = self.W_out @ h
        # Only the top handful matter; argpartition avoids a full V-sort per call.
        m = min(len(scores), max(k * 4, k) + 20)
        top = np.argpartition(-scores, m - 1)[:m]
        order = top[np.argsort(-scores[top])]
        out: List[str] = []
        seen: set = set()
        for idx in order:
            w = self.inv_vocab[int(idx)]
            if w in seen or not _WORD_RE.fullmatch(w):
                continue
            out.append(w)
            seen.add(w)
            if len(out) >= k:
                break
        if len(out) < k:  # rare: top-m were mostly filtered; do the full sort
            for idx in np.argsort(-scores):
                w = self.inv_vocab[int(idx)]
                if w in seen or not _WORD_RE.fullmatch(w):
                    continue
                out.append(w)
                seen.add(w)
                if len(out) >= k:
                    break
        return out


# ─────────────────────────── encoder object ────────────────────────────────

@dataclass
class NeuralStegoEncoder:
    """CBOW top-k encoder/decoder over a shared predictor.

    `k` is the number of candidates per slot (must be a power of two); each slot
    carries `bits_per_slot = log2(k)` bits. `window` is the context radius.
    """

    predictor: object
    k: int = 4
    window: int = 2

    def __post_init__(self) -> None:
        if self.k < 2 or (self.k & (self.k - 1)) != 0:
            raise ValueError("k must be a power of two >= 2")
        self.bits_per_slot = int(math.log2(self.k))

    # --- slot selection (identical for encode and decode) ---

    def _context(self, words: List[str], pos: int) -> List[str]:
        return words[pos - self.window:pos] + words[pos + 1:pos + 1 + self.window]

    def _select_slots(self, words: List[str]) -> List[int]:
        """Positions carrying payload. Depends only on anchor context, so the
        decoder reproduces it exactly from the stego words.

        Invariance (critical): we examine a *fixed grid* of positions spaced
        ``window+1`` apart and consume a grid cell on every examined position,
        whether or not it becomes a usable slot. Because examined positions are
        >= window+1 apart, no examined position ever lies in another's context
        window, and the only modified words are selected slots (a subset of the
        examined positions). So every position's context consists solely of
        unmodified anchor words, and the per-position usability test
        (in-vocab + >= k candidates) yields the identical result at decode time.
        A content-dependent *sliding* scan (advancing by 1 on failure) would let
        a downstream slot's changed word flip an earlier position's decision and
        desynchronize encoder/decoder — hence the unconditional grid advance.
        """
        slots: List[int] = []
        last = -(self.window + 1)
        n = len(words)
        for pos in range(self.window, n - self.window):
            if pos - last < self.window + 1:
                continue
            last = pos   # consume this grid cell whether or not it is usable
            ctx = self._context(words, pos)
            if not all(self.predictor.contains(w) for w in ctx):
                continue
            if len(self.predictor.predict_topk(ctx, self.k)) < self.k:
                continue
            slots.append(pos)
        return slots

    def capacity_bits(self, cover: str) -> int:
        words = _tokens_lower(cover)
        return len(self._select_slots(words)) * self.bits_per_slot

    # --- encode / decode ---

    def encode_bits(self, cover: str, bits: str) -> str:
        if any(c not in "01" for c in bits):
            raise ValueError("bits must contain only '0' and '1'")
        tokens = _TOKEN_RE.findall(cover)
        word_tok_idx = [i for i, t in enumerate(tokens) if _WORD_RE.fullmatch(t)]
        words = [tokens[i].lower() for i in word_tok_idx]
        slots = self._select_slots(words)

        capacity = len(slots) * self.bits_per_slot
        if len(bits) > capacity:
            raise ValueError(
                f"payload needs {len(bits)} bits but cover holds {capacity}")
        padded = bits.ljust(capacity, "0")

        for i, pos in enumerate(slots):
            chunk = padded[i * self.bits_per_slot:(i + 1) * self.bits_per_slot]
            sel = int(chunk, 2)
            cands = self.predictor.predict_topk(self._context(words, pos), self.k)
            chosen = cands[sel]
            words[pos] = chosen                 # keep context view in sync
            tokens[word_tok_idx[pos]] = chosen  # write into output tokens
        return "".join(tokens)

    def decode_bits(self, stego: str, n_bits: int) -> str:
        tokens = _TOKEN_RE.findall(stego)
        words = [t.lower() for t in tokens if _WORD_RE.fullmatch(t)]
        slots = self._select_slots(words)
        bits: List[str] = []
        for pos in slots:
            cands = self.predictor.predict_topk(self._context(words, pos), self.k)
            w = words[pos]
            try:
                idx = cands.index(w)
            except ValueError as e:
                raise ValueError(
                    f"observed word {w!r} not in recomputed top-{self.k} at "
                    f"position {pos}; predictor/model mismatch") from e
            bits.append(f"{idx:0{self.bits_per_slot}b}")
        return "".join(bits)[:n_bits]

    def encode(self, cover: str, payload: str) -> Tuple[str, int]:
        """Return (stego_text, n_bits) so the caller can decode back exactly."""
        bits = text_to_bits(payload)
        return self.encode_bits(cover, bits), len(bits)

    def decode(self, stego: str, n_bits: int) -> str:
        return bits_to_text(self.decode_bits(stego, n_bits))


# ─────────────────────────── dataset builder ───────────────────────────────

def make_entry(encoder: NeuralStegoEncoder, cover: str, payload: str
               ) -> Optional[DatasetEntry]:
    """One (cover, stego, payload) record, or None if the cover is too short."""
    bits = text_to_bits(payload)
    capacity = encoder.capacity_bits(cover)
    if capacity < len(bits):
        return None
    stego = encoder.encode_bits(cover, bits)
    return DatasetEntry(
        text=stego,
        label="stego",
        encoding_method=ENCODING_METHOD,
        payload=payload,
        source="generated:neural_cbow",
        extra={
            "cover": cover,
            "n_bits": len(bits),
            "k": encoder.k,
            "window": encoder.window,
            "capacity_bits": capacity,
        },
    )


def build_dataset(encoder: NeuralStegoEncoder, covers: Sequence[str],
                  payloads: Sequence[str], *, name: str = "mcc-neural-encoded",
                  seed: int = 42) -> Dataset:
    if not payloads:
        raise ValueError("need at least one payload")
    rng = random.Random(seed)
    order = list(range(len(payloads)))
    rng.shuffle(order)
    entries: List[DatasetEntry] = []
    for i, cover in enumerate(covers):
        payload = payloads[order[i % len(order)]]
        entry = make_entry(encoder, cover, payload)
        if entry is not None:
            entries.append(entry)
    return Dataset(name=name, entries=entries)


# ─────────────────────────── corpus → sentences ────────────────────────────

def corpus_sentences(texts: Sequence[str], *, min_tokens: int = 2,
                     max_tokens: int = 40,
                     max_sentences: Optional[int] = None) -> List[List[str]]:
    """Lowercased \\w+ token sequences, one per line.

    Lines outside [min_tokens, max_tokens] are dropped — very long lines are
    usually minified JSON / code blobs that bloat training without helping the
    word model. `max_sentences` caps the total so training stays fast on a large
    harvested corpus (CBOW training is a pure-Python SGNS loop).
    """
    sentences: List[List[str]] = []
    for text in texts:
        for line in text.splitlines():
            toks = _tokens_lower(line)
            if min_tokens <= len(toks) <= max_tokens:
                sentences.append(toks)
                if max_sentences is not None and len(sentences) >= max_sentences:
                    return sentences
    return sentences


DEFAULT_PAYLOADS = ["ok", "hi", "go", "42", "no", "yes"]  # short: neural capacity is low


# ─────────────────────────── CLI ───────────────────────────────────────────

def _build_predictor(sentences: Sequence[Sequence[str]], backend: str, window: int,
                     *, dim: int, epochs: int, min_count: int):
    if backend == "word2vec":
        try:
            return Word2VecCBOWPredictor.train(
                sentences, window=window, vector_size=dim, epochs=epochs,
                min_count=min_count)
        except ImportError:
            print("  gensim unavailable (no wheel for this Python / C build failed); "
                  "falling back to the numpy CBOW — a real trained neural model, "
                  "no gensim needed", file=sys.stderr)
            backend = "numpy"
    if backend == "numpy":
        return NumpyCBOWPredictor(
            dim=dim, window=window, epochs=epochs, min_count=min_count).train(sentences)
    return CooccurrencePredictor(window=window).train(sentences)


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a neural (CBOW top-k) stego dataset from a cover corpus.")
    ap.add_argument("--corpus", default="data/corpus.jsonl",
                    help="training corpus JSONL (ResponseRecord format) for the predictor")
    ap.add_argument("--covers", default=None,
                    help="cover corpus JSONL (default: reuse --corpus)")
    ap.add_argument("--out", default="data/benchmark/mcc-neural-encoded/mcc-neural-encoded.jsonl",
                    help="output dataset JSONL")
    ap.add_argument("--backend", choices=["word2vec", "numpy", "cooccurrence"],
                    default="word2vec",
                    help="predictor backend: word2vec (gensim, real neural), "
                         "numpy (real neural, no gensim/C build), cooccurrence "
                         "(stdlib stand-in). word2vec auto-falls back to numpy.")
    ap.add_argument("--k", type=int, default=4, help="candidates per slot (power of two)")
    ap.add_argument("--window", type=int, default=2, help="context radius")
    ap.add_argument("--limit", type=int, default=300,
                    help="use at most N covers (default 300; 0 = all)")
    ap.add_argument("--max-cover-words", type=int, default=60,
                    help="skip covers longer than this (default 60); long blobs are "
                         "slow and make poor cover responses")
    ap.add_argument("--dim", type=int, default=32, help="embedding dim (numpy/word2vec)")
    ap.add_argument("--epochs", type=int, default=3, help="training epochs")
    ap.add_argument("--min-count", type=int, default=2,
                    help="drop words rarer than this from the model vocab")
    ap.add_argument("--max-sentences", type=int, default=4000,
                    help="cap training sentences for speed (default 4000; 0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    train_texts = [r.text for r in read_jsonl(args.corpus) if r.text.strip()]
    if not train_texts:
        raise SystemExit(f"no training texts in {args.corpus}")
    sentences = corpus_sentences(
        train_texts, max_sentences=(args.max_sentences or None))
    print(f"training {args.backend} predictor on {len(sentences)} sentences...",
          file=sys.stderr)
    predictor = _build_predictor(
        sentences, args.backend, args.window,
        dim=args.dim, epochs=args.epochs, min_count=args.min_count)
    encoder = NeuralStegoEncoder(predictor, k=args.k, window=args.window)

    cover_texts = ([r.text for r in read_jsonl(args.covers) if r.text.strip()]
                   if args.covers else train_texts)
    # Keep covers that are prose-sized: long enough to hold a payload, short enough
    # to be a plausible response and fast to embed.
    cover_texts = [c for c in cover_texts
                   if 1 <= len(_tokens_lower(c)) <= args.max_cover_words]
    if args.limit:
        cover_texts = cover_texts[:args.limit]
    if not cover_texts:
        raise SystemExit("no covers in the chosen length range; raise --max-cover-words")

    dataset = build_dataset(encoder, cover_texts, DEFAULT_PAYLOADS, seed=args.seed)
    n = write_dataset(dataset, args.out)
    skipped = len(cover_texts) - n
    print(f"wrote {n} neural records to {args.out} ({skipped} covers too short)")
    print(f"  backend={args.backend}  k={args.k}  window={args.window}  "
          f"bits/slot={encoder.bits_per_slot}  encoding_method={ENCODING_METHOD!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
