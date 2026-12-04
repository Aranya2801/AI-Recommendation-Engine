"""How much of the sequential signal survives if timestamp ties are shuffled?

    python scripts/tie_ablation.py

Builds the leave-one-out split twice, once keeping the ratings.dat order
inside equal timestamps and once shuffling it (3 shuffles), then evaluates the
cheap models with their tuned config on the validation item. SASRec is left
out because one run takes ~45 minutes on CPU; see the README.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recengine.data import leave_one_out, load_ml1m  # noqa: E402
from recengine.evaluate import evaluate  # noqa: E402
from recengine.models import MODELS  # noqa: E402

MODELS_TO_RUN = ["Pop", "EASE", "Markov"]


def tuned(model):
    df = pd.read_csv("results/tuning.csv")
    df = df[df.model == model]
    return json.loads(df.loc[df["NDCG@10"].idxmax()].params)


def main():
    ratings, _ = load_ml1m("data/ml-1m")
    s = ratings.sort_values(["user", "ts"], kind="stable")
    same_user = s.user.values[1:] == s.user.values[:-1]
    same_ts = same_user & (s.ts.values[1:] == s.ts.values[:-1])
    print(f"consecutive same-user pairs with identical timestamp: {same_ts.sum() / same_user.sum():.1%}")

    variants = [("file order", "file", 0)] + [(f"shuffled ties (seed {k})", "random", k) for k in range(3)]
    rows = []
    for label, tb, seed in variants:
        split = leave_one_out(ratings, tie_break=tb, seed=seed)
        for name in MODELS_TO_RUN:
            m = MODELS[name](**tuned(name)).fit(split)
            r = evaluate(m, split, "valid")
            rows.append({"split": label, "model": name, "HR@10": r["HR@10"], "NDCG@10": r["NDCG@10"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/tie_ablation.csv", index=False)
    print(df.pivot(index="split", columns="model", values="NDCG@10").round(4))


if __name__ == "__main__":
    main()
