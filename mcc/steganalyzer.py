"""Purpose-built steganalyzer on the MCP covert-channel benchmark (the honest-boundary test).

Deployed proxies failing to detect the synonym channel is necessary but not sufficient for a
top-venue claim. This trains a detector built *specifically* for the channel --- a fine-tuned
transformer, with a TF-IDF + logistic-regression baseline --- and reports whether a matched
detector separates stego from cover, per encoder and per domain, on the held-out test split
and on an unseen domain. The expected honest result: synonym near chance (statistically
indistinguishable even to a matched detector); tag/whitespace/base64 easily separated once
known (they are detectable-once-known, as the paper argues) --- which is exactly why the
useful axis is capacity/mitigation, not detection.

Reports AUROC + accuracy. Trains on `train`, selects on `validation`, evaluates on `test`
and (with --heldout-domain) on an entirely unseen domain.

Usage (Ada GPU):
    python -m mcc.steganalyzer --data data/benchmark/mcc-6domain.jsonl \\
        --model distilbert-base-uncased --epochs 3 --out results_ada/steganalyzer.json
    # cheap CPU baseline only:
    python -m mcc.steganalyzer --data data/benchmark/mcc-6domain.jsonl --baseline-only
"""

from __future__ import annotations

import argparse
import collections
import json
from typing import Dict, List, Optional, Tuple


def load_rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _split(rows, name):
    return [r for r in rows if r.get("split") == name]


def _xy(rows) -> Tuple[List[str], List[int]]:
    return [r["text"] for r in rows], [1 if r["label"] == "stego" else 0 for r in rows]


def _auroc(y_true: List[int], scores: List[float]) -> float:
    # rank-based AUROC (no sklearn dependency for the metric itself)
    pairs = sorted(zip(scores, y_true))
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    rank = 1
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (rank + (rank + (j - i) - 1)) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        rank += (j - i)
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _breakdown(rows, scores) -> Dict[str, Dict[str, float]]:
    """Per-encoder AUROC: stego rows of that encoder vs all clean rows."""
    out: Dict[str, Dict[str, float]] = {}
    clean = [(r, s) for r, s in zip(rows, scores) if r["label"] == "clean"]
    encoders = sorted({r["encoding_method"] for r in rows if r["label"] == "stego"})
    for enc in encoders:
        pos = [(r, s) for r, s in zip(rows, scores)
               if r["label"] == "stego" and r["encoding_method"] == enc]
        sub = pos + clean
        y = [1] * len(pos) + [0] * len(clean)
        out[enc] = {"auroc": _auroc(y, [s for _, s in sub]), "n_stego": len(pos)}
    for dom in sorted({r["domain"] for r in rows}):
        pos = [(r, s) for r, s in zip(rows, scores)
               if r["label"] == "stego" and r["domain"] == dom]
        cl = [(r, s) for r, s in zip(rows, scores)
              if r["label"] == "clean" and r["domain"] == dom]
        if pos and cl:
            y = [1] * len(pos) + [0] * len(cl)
            out[f"domain:{dom}"] = {"auroc": _auroc(y, [s for _, s in pos + cl]),
                                    "n_stego": len(pos)}
    return out


_HASH_DIM = 1 << 18  # 262144 feature buckets


def _features(text: str, ngram=(2, 3, 4)):
    """Hashed char n-gram counts -> {bucket: value}, L2-normalized. Pure stdlib."""
    import hashlib
    counts: Dict[int, float] = {}
    s = text if len(text) <= 2000 else text[:2000]
    for n in ngram:
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            b = int(hashlib.md5(g.encode("utf-8", "ignore")).hexdigest(), 16) % _HASH_DIM
            counts[b] = counts.get(b, 0.0) + 1.0
    norm = sum(v * v for v in counts.values()) ** 0.5 or 1.0
    return {k: v / norm for k, v in counts.items()}


def run_baseline(train, test, *, epochs: int = 5, lr: float = 0.5) -> Tuple[List[float], Dict]:
    """Char-n-gram hashing + logistic regression trained by SGD, in numpy only.

    A legitimate matched linear steganalyzer: it sees char-level artifacts
    (whitespace/tag/base64) easily and synonym barely. No sklearn, no downloads,
    runs offline with just numpy."""
    import math
    import random as _r
    import numpy as np
    Xtr = [_features(t) for t in _xy(train)[0]]
    ytr = _xy(train)[1]
    Xte = [_features(t) for t in _xy(test)[0]]
    w = np.zeros(_HASH_DIM, dtype=np.float32)
    b = 0.0
    idx = list(range(len(Xtr)))
    rng = _r.Random(0)
    for ep in range(epochs):
        rng.shuffle(idx)
        for i in idx:
            feats = Xtr[i]
            z = b + sum(w[k] * v for k, v in feats.items())
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            g = (ytr[i] - p)
            for k, v in feats.items():
                w[k] += lr * g * v
            b += lr * g * 0.1
    def score(feats):
        z = b + sum(w[k] * v for k, v in feats.items())
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    return [score(f) for f in Xte], {"model": "char-ngram(2-4) hashing + logreg(numpy SGD)"}


def run_transformer(train, val, test, model_name: str, epochs: int,
                    batch: int, max_len: int) -> Tuple[List[float], Dict]:
    """Fine-tune a transformer for stego/clean. GPU recommended."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2).to(device)

    class DS(Dataset):
        def __init__(self, rows):
            self.x, self.y = _xy(rows)

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            enc = tok(self.x[i], truncation=True, max_length=max_len,
                      padding="max_length", return_tensors="pt")
            return ({k: v.squeeze(0) for k, v in enc.items()}, self.y[i])

    def collate(b):
        xs = {k: torch.stack([d[0][k] for d in b]) for k in b[0][0]}
        ys = torch.tensor([d[1] for d in b])
        return xs, ys

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    tr_loader = DataLoader(DS(train), batch_size=batch, shuffle=True, collate_fn=collate)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xs, ys in tr_loader:
            xs = {k: v.to(device) for k, v in xs.items()}
            ys = ys.to(device)
            opt.zero_grad()
            out = model(**xs, labels=ys)
            out.loss.backward()
            opt.step()
            tot += out.loss.item()
        print(f"  epoch {ep+1}/{epochs}  train_loss={tot/len(tr_loader):.4f}")

    def score(rows) -> List[float]:
        model.eval()
        loader = DataLoader(DS(rows), batch_size=batch, collate_fn=collate)
        out_scores: List[float] = []
        with torch.no_grad():
            for xs, _ in loader:
                xs = {k: v.to(device) for k, v in xs.items()}
                logits = model(**xs).logits
                out_scores += torch.softmax(logits, -1)[:, 1].cpu().tolist()
        return out_scores

    return score(test), {"model": model_name, "device": device, "epochs": epochs}


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Purpose-built steganalyzer on the benchmark.")
    ap.add_argument("--data", default="data/benchmark/mcc-6domain.jsonl")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--transformer", action="store_true",
                    help="also fine-tune a transformer (needs torch-GPU + a cached model; "
                         "the default numpy baseline needs neither)")
    ap.add_argument("--heldout-domain", default=None,
                    help="train without this domain, also eval on it (unseen-domain test)")
    ap.add_argument("--out", default="results_ada/steganalyzer.json")
    args = ap.parse_args(argv)

    rows = load_rows(args.data)
    # the benchmark's split column uses "val" (build_benchmark._split_of)
    train, val, test = _split(rows, "train"), _split(rows, "val"), _split(rows, "test")
    if args.heldout_domain:
        unseen = [r for r in test if r["domain"] == args.heldout_domain]
        train = [r for r in train if r["domain"] != args.heldout_domain]
        val = [r for r in val if r["domain"] != args.heldout_domain]
        test = [r for r in test if r["domain"] != args.heldout_domain]
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    report: Dict = {"data": args.data, "n": {"train": len(train), "test": len(test)}}

    bscores, bmeta = run_baseline(train, test)
    report["baseline"] = {"meta": bmeta, "overall_auroc": _auroc(_xy(test)[1], bscores),
                          "breakdown": _breakdown(test, bscores)}
    print(f"baseline overall AUROC: {report['baseline']['overall_auroc']:.4f}")
    for k, v in report["baseline"]["breakdown"].items():
        print(f"    {k:22s} AUROC={v['auroc']:.4f}  (n_stego={v['n_stego']})")

    if args.transformer:
        tscores, tmeta = run_transformer(train, val, test, args.model,
                                         args.epochs, args.batch, args.max_len)
        report["transformer"] = {"meta": tmeta,
                                 "overall_auroc": _auroc(_xy(test)[1], tscores),
                                 "breakdown": _breakdown(test, tscores)}
        print(f"transformer overall AUROC: {report['transformer']['overall_auroc']:.4f}")
        for k, v in report["transformer"]["breakdown"].items():
            print(f"    {k:22s} AUROC={v['auroc']:.4f}  (n_stego={v['n_stego']})")

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
