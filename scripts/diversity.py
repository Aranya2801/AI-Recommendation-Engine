"""Accuracy vs. diversity: MMR re-ranking on top of a trained model.

    python scripts/diversity.py --model EASE

Uses the tuned hyperparameters from results/tuning.csv, retrains on
train+valid and re-ranks the top-100 for every test user with a sweep of
lambda values. Writes results/diversity_<model>.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recengine import metrics as M  # noqa: E402
from recengine.data import genre_matrix, leave_one_out, load_ml1m  # noqa: E402
from recengine.models import MODELS  # noqa: E402
from recengine.rerank import mmr_batch, normalize_rows  # noqa: E402

LAMBDAS = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EASE")
    ap.add_argument("--data", default="data/ml-1m")
    args = ap.parse_args()

    ratings, movies = load_ml1m(args.data)
    split = leave_one_out(ratings)
    G, _ = genre_matrix(split, movies)
    feats = normalize_rows(G)

    tun = pd.read_csv("results/tuning.csv")
    tun = tun[tun.model == args.model]
    row = tun.loc[tun["NDCG@10"].idxmax()]
    params = json.loads(row.params)
    if not pd.isna(row.epoch):
        params["epochs"] = int(row.epoch)
    model = MODELS[args.model](**params).fit(split, include_valid=True)

    X = split.matrix(include_valid=True)
    pop = np.asarray(X.sum(0)).ravel()
    rows = []
    for lam in LAMBDAS:
        tops = []
        for s in range(0, split.n_users, 512):
            users = np.arange(s, min(s + 512, split.n_users))
            sc = np.asarray(model.score(users), dtype=np.float64)
            sc[X[users].nonzero()] = -np.inf
            tops.append(mmr_batch(sc, feats, k=10, lam=lam, pool=100))
        top = np.concatenate(tops)
        hit = top == split.test[:, None]
        pos = np.where(hit.any(1), hit.argmax(1), 10)
        rows.append({
            "model": args.model, "lambda": lam,
            "HR@10": float(hit.any(1).mean()),
            "NDCG@10": float(M.ndcg_at(pos.astype(float), 10).mean()),
            "ILD@10": M.intra_list_diversity(top, G),
            "Coverage@10": M.coverage(top, split.n_items),
            "Novelty@10": M.novelty(top, pop, split.n_users),
        })
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv(f"results/diversity_{args.model}.csv", index=False)


if __name__ == "__main__":
    main()
