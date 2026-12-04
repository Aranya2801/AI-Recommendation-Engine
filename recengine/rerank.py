"""Maximal Marginal Relevance re-ranking (Carbonell & Goldstein, SIGIR 1998).

Given candidates with relevance scores, pick items one at a time maximising

    lam * rel(i) - (1 - lam) * max_{j already picked} sim(i, j)

lam = 1 gives back the original order, smaller lam trades accuracy for a
more varied list. Item similarity here is cosine over genre one-hots, which is
crude (ML-1M only has 18 genres) but it is cheap and easy to interpret.
"""
from __future__ import annotations

import numpy as np


def normalize_rows(F) -> np.ndarray:
    F = F.toarray() if hasattr(F, "toarray") else np.asarray(F, dtype=np.float64)
    return F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-12, None)


def mmr(cands: np.ndarray, rel: np.ndarray, feats: np.ndarray, k: int, lam: float) -> np.ndarray:
    """Re-rank one user's candidate list. feats must be row-normalised."""
    if lam >= 1.0 or len(cands) <= 1:
        return cands[np.argsort(-rel, kind="stable")[:k]]
    # min-max so lam means the same thing for every user and every model
    r = (rel - rel.min()) / (rel.max() - rel.min() + 1e-12)
    S = feats[cands] @ feats[cands].T
    picked = [int(np.argmax(r))]
    max_sim = S[picked[0]].copy()
    free = np.ones(len(cands), dtype=bool)
    free[picked[0]] = False
    while len(picked) < min(k, len(cands)):
        obj = lam * r - (1 - lam) * max_sim
        obj[~free] = -np.inf
        j = int(np.argmax(obj))
        picked.append(j)
        free[j] = False
        max_sim = np.maximum(max_sim, S[j])
    return cands[picked]


def mmr_batch(scores: np.ndarray, feats: np.ndarray, k: int = 10, lam: float = 0.8,
              pool: int = 100) -> np.ndarray:
    """MMR over the top-`pool` items of every row of a score matrix."""
    top = np.argpartition(-scores, pool, axis=1)[:, :pool]
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    for r in range(scores.shape[0]):
        c = top[r]
        out[r] = mmr(c, scores[r, c], feats, k, lam)
    return out
