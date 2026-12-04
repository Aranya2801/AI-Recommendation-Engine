"""Ranking metrics for the leave-one-out setting (one relevant item per user).

With a single held-out item, HR@k equals Recall@k, and NDCG@k reduces to
1 / log2(rank + 2) when the item makes the top k. Ranks are 0-based.
"""
from __future__ import annotations

import numpy as np


def rank_of_target(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """0-based rank of target[u] within scores[u].

    Ties are split evenly (expected rank under random tie-breaking). Without
    this, a model that gives many items the same score (popularity, or an
    untrained net) gets either a free lunch or an unfair penalty depending on
    which way you break ties.
    """
    t = scores[np.arange(len(target)), target][:, None]
    greater = (scores > t).sum(1)
    equal = (scores == t).sum(1) - 1
    return greater + 0.5 * equal


def hit_at(rank: np.ndarray, k: int) -> np.ndarray:
    return (rank < k).astype(np.float64)


def ndcg_at(rank: np.ndarray, k: int) -> np.ndarray:
    out = 1.0 / np.log2(rank + 2.0)
    out[rank >= k] = 0.0
    return out


def mrr(rank: np.ndarray) -> np.ndarray:
    return 1.0 / (rank + 1.0)


def coverage(topk: np.ndarray, n_items: int) -> float:
    return len(np.unique(topk)) / n_items


def novelty(topk: np.ndarray, item_pop: np.ndarray, n_users: int) -> float:
    """Mean self-information -log2(p(i)) of recommended items (Zhou et al. 2010)."""
    p = np.clip(item_pop[topk] / n_users, 1e-12, None)
    return float(np.mean(-np.log2(p)))


def intra_list_diversity(topk: np.ndarray, item_feats) -> float:
    """Average pairwise (1 - cosine) between items of each list.

    item_feats is an (n_items, d) dense or sparse matrix, here the genre one-hots.
    """
    F = item_feats.toarray() if hasattr(item_feats, "toarray") else np.asarray(item_feats)
    F = F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-12, None)
    vals = []
    k = topk.shape[1]
    for row in topk:
        S = F[row] @ F[row].T
        vals.append((k * k - S.sum()) / (k * (k - 1)))
    return float(np.mean(vals))
