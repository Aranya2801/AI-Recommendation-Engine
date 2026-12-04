"""Tune every model on the validation split, then retrain and test.

    python scripts/run_benchmark.py                      # everything
    python scripts/run_benchmark.py --models EASE iALS   # a subset
    python scripts/run_benchmark.py --stage tune         # only the grid search

Results are appended to results/tuning.csv and results/test_runs.csv as they
come in, and finished configs are skipped on a rerun, so the script can be
stopped and restarted. Per-user metrics of the test runs go to
results/per_user/<model>_seed<k>.npz (used by analyze.py for significance tests).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recengine.data import download_ml1m, genre_matrix, leave_one_out, load_ml1m  # noqa: E402
from recengine.evaluate import evaluate, sample_negatives  # noqa: E402
from recengine.models import MODELS  # noqa: E402

RESULTS = Path("results")
STOCHASTIC = {"iALS", "BPR-MF", "NeuMF", "SASRec"}
TORCH_MODELS = {"BPR-MF", "NeuMF", "SASRec"}
NOT_PARAMS = {"eval_every", "final_seeds"}


def grid(space: dict):
    keys = [k for k in space if k not in NOT_PARAMS]
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def key_of(model: str, params: dict) -> str:
    return model + " " + json.dumps(params, sort_keys=True)


def append_rows(path: Path, rows: list[dict]):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def tune(name, space, split, done):
    rows = []
    cls = MODELS[name]
    for params in grid(space):
        k = key_of(name, params)
        if k in done:
            continue
        t0 = time.time()
        if name in TORCH_MODELS:
            def cb(ep, m):
                r = evaluate(m, split, "valid")
                print(f"    epoch {ep:3d}  val NDCG@10 {r['NDCG@10']:.4f}", flush=True)
                return r
            model = cls(**params).fit(split, callback=cb, eval_every=space.get("eval_every", 5))
            for ep, loss, r in model.history:
                rows.append({"key": k, "model": name, "params": json.dumps(params),
                             "epoch": ep, "loss": loss, **r})
        else:
            model = cls(**params).fit(split)
            r = evaluate(model, split, "valid")
            rows.append({"key": k, "model": name, "params": json.dumps(params),
                         "epoch": None, "loss": None, **r})
        best = max(r["NDCG@10"] for r in rows if r["key"] == k)
        print(f"  {name} {params}  val NDCG@10 {best:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        append_rows(RESULTS / "tuning.csv", [r for r in rows if r["key"] == k])
    return rows


def best_config(name: str) -> dict:
    df = pd.read_csv(RESULTS / "tuning.csv")
    df = df[df.model == name]
    row = df.loc[df["NDCG@10"].idxmax()]
    params = json.loads(row.params)
    if name in TORCH_MODELS:
        params["epochs"] = int(row.epoch)
    return params


def test(name, cfg, split, negatives, genres, done):
    params = best_config(name)
    seeds = cfg["models"][name].get("final_seeds", cfg["final"]["seeds"])
    seeds = seeds if name in STOCHASTIC else [0]
    (RESULTS / "per_user").mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        p = dict(params)
        if name in STOCHASTIC:
            p["seed"] = seed
        k = key_of(name, p)
        if k in done:
            continue
        t0 = time.time()
        model = MODELS[name](**p).fit(split, include_valid=True)
        fit_s = time.time() - t0
        res, per_user, _ = evaluate(model, split, "test", negatives=negatives,
                                    sampled_sizes=(100, 500, 1000),
                                    return_per_user=True, item_feats=genres)
        np.savez_compressed(RESULTS / "per_user" / f"{name}_seed{seed}.npz", **per_user)
        append_rows(RESULTS / "test_runs.csv", [{"key": k, "model": name, "seed": seed,
                                                 "params": json.dumps(p), "fit_seconds": fit_s, **res}])
        print(f"  TEST {name} seed={seed}  NDCG@10 {res['NDCG@10']:.4f}  "
              f"HR@10 {res['HR@10']:.4f}  sampled HR@10 {res['sampled_HR@10']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ml1m.toml")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--stage", choices=["tune", "test", "all"], default="all")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = tomllib.loads(Path(args.config).read_text())
    RESULTS.mkdir(exist_ok=True)

    root = Path(cfg["data"]["root"])
    if not (root / "ratings.dat").exists():
        root = download_ml1m(root.parent)
    ratings, movies = load_ml1m(root)
    split = leave_one_out(ratings, cfg["data"]["min_user_inter"])
    genres, _ = genre_matrix(split, movies)
    print(f"ML-1M: {split.n_users} users, {split.n_items} items, "
          f"{len(split.train)} train interactions", flush=True)
    negatives = sample_negatives(split, cfg["data"]["negatives"], cfg["data"]["neg_seed"])

    names = args.models or list(cfg["models"])
    for name in names:
        space = cfg["models"][name]
        if args.stage in ("tune", "all"):
            done = set()
            if (RESULTS / "tuning.csv").exists():
                done = set(pd.read_csv(RESULTS / "tuning.csv").key)
            print(f"[tune] {name}", flush=True)
            tune(name, space, split, done)
        if args.stage in ("test", "all"):
            done = set()
            if (RESULTS / "test_runs.csv").exists():
                done = set(pd.read_csv(RESULTS / "test_runs.csv").key)
            print(f"[test] {name}  best = {best_config(name)}", flush=True)
            test(name, cfg, split, negatives, genres, done)


if __name__ == "__main__":
    main()
