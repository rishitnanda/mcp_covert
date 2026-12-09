"""Dependency-free text embedding + small classifiers for the content-based
defenses (MCP-Guard class). Feature hashing avoids any model download; logistic
regression and k-means are implemented in numpy so the package stays stdlib+numpy.

These are faithful *stand-ins* for the embedding-classifier defense class (finitely
many decision regions), used to demonstrate Corollary 1 empirically -- not the exact
MCP-Guard weights, which are not distributed here.
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Sequence, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash(s: str) -> int:
    return int(hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest(), 16)


class FeatureHashEmbedder:
    """Signed feature hashing of word unigrams + bigrams into an L2-normalized vector.
    Deterministic (hashlib, not Python's salted hash), so embeddings reproduce."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        toks = _tokens(text)
        grams = toks + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]
        for g in grams:
            h = _hash(g)
            idx = h % self.dim
            v[idx] += 1.0 if (h // self.dim) % 2 == 0 else -1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim))
        return np.vstack([self.embed(t) for t in texts])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logistic_fit(X: np.ndarray, y: np.ndarray, epochs: int = 400, lr: float = 0.5,
                 l2: float = 1e-3) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        p = _sigmoid(X @ w + b)
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w)
        b -= lr * float(g.mean())
    return w, b


def logistic_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return _sigmoid(X @ w + b)


def kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0
           ) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for j in range(k):
            pts = X[labels == j]
            if len(pts):
                centers[j] = pts.mean(axis=0)
    return centers, labels


def nearest_region(x: np.ndarray, centers: np.ndarray) -> int:
    return int(((centers - x) ** 2).sum(axis=1).argmin())
