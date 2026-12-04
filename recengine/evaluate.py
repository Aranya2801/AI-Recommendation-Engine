from __future__ import annotations

import numpy as np

from . import metrics as M
from .data import Split


def sample_negatives(split: Split, n_neg: int = 99, seed: int = 0) -> np.ndarray:
    """n_neg items per user that the user never interacted with (train/valid/test).

    This is the protocol from NCF (He et al. 2017) and many later papers: rank
    the held-out item against 99 random negatives instead of the whole catalog.
    The negatives are fixed by the seed so every model sees the same ones.
    """
    rng = np.random.default_rng(seed)
    seen = split.matrix(include_valid=True).tolil().rows
    out = np.empty((split.n_users, n_neg), dtype=np.int64)
    for u in range(split.n_users):
        banned = set(seen[u])
        banned.add(int(split.test[u]))
        picked = []
        while len(picked) < n_neg:
            cand = rng.integers(0, split.n_items, size=2 * n_neg)
            for c in cand:
                c = int(c)
                if c not in banned:
                    banned.add(c)
                    picked.append(c)
                    if len(picked) == n_neg:
                        break
        out[u] = picked
    return out


def evaluate(model, split: Split, stage: str = "valid", ks=(10, 20),
             negatives: np.ndarray | None = None, batch_size: int = 512,
             sampled_sizes=(100,), return_per_user: bool = False, item_feats=None):
    """Full-ranking evaluation (+ sampled metrics if negatives are given).

    stage="valid": the model must have been fit on train only, target = valid item.
    stage="test":  the model must have been fit on train+valid, target = test item.
    Items the user already interacted with are removed from the ranking.

    For the sampled protocol the candidate list is the target plus the first
    n-1 columns of `negatives`, for every n in sampled_sizes. Taking a prefix
    of a uniform sample without replacement is again a uniform sample, so one
    (n_users, 999) array covers 100, 500 and 1000 candidates at once.
    """
    assert stage in ("valid", "test")
    include_valid = stage == "test"
    X = split.matrix(include_valid=include_valid)
    target = split.valid if stage == "valid" else split.test
    item_pop = np.asarray(X.sum(0)).ravel()
    kmax = max(ks)

    if negatives is not None:
        sampled_sizes = [n for n in sampled_sizes if n - 1 <= negatives.shape[1]]
    ranks, tops = [], []
    sranks = {n: [] for n in sampled_sizes}
    for start in range(0, split.n_users, batch_size):
        users = np.arange(start, min(start + batch_size, split.n_users))
        scores = np.asarray(model.score(users), dtype=np.float64)
        seen = X[users]
        scores[seen.nonzero()] = -np.inf
        t = target[users]
        ranks.append(M.rank_of_target(scores, t))

        top = np.argpartition(-scores, kmax, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(scores, top, 1), axis=1, kind="stable")
        tops.append(np.take_along_axis(top, order, 1))

        if negatives is not None:
            zero = np.zeros(len(users), dtype=np.int64)
            for n in sampled_sizes:
                cand = np.concatenate([t[:, None], negatives[users, :n - 1]], axis=1)
                sc = np.take_along_axis(scores, cand, 1)
                sranks[n].append(M.rank_of_target(sc, zero))

    rank = np.concatenate(ranks)
    topk = np.concatenate(tops)
    res, per_user = {}, {}
    for k in ks:
        per_user[f"HR@{k}"] = M.hit_at(rank, k)
        per_user[f"NDCG@{k}"] = M.ndcg_at(rank, k)
    per_user["MRR"] = M.mrr(rank)
    for name, v in per_user.items():
        res[name] = float(v.mean())
    res["Coverage@10"] = M.coverage(topk[:, :10], split.n_items)
    res["Novelty@10"] = M.novelty(topk[:, :10], item_pop, split.n_users)
    if item_feats is not None:
        res["ILD@10"] = M.intra_list_diversity(topk[:, :10], item_feats)

    if negatives is not None:
        for n in sampled_sizes:
            srank = np.concatenate(sranks[n])
            tag = "sampled" if n == 100 else f"sampled{n}"
            per_user[f"{tag}_HR@10"] = M.hit_at(srank, 10)
            per_user[f"{tag}_NDCG@10"] = M.ndcg_at(srank, 10)
            res[f"{tag}_HR@10"] = float(per_user[f"{tag}_HR@10"].mean())
            res[f"{tag}_NDCG@10"] = float(per_user[f"{tag}_NDCG@10"].mean())

    if return_per_user:
        return res, per_user, topk
    return res
