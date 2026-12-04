"""Loading MovieLens-1M and building the leave-one-out splits.

All ratings are treated as implicit feedback (a rating means "the user watched
it"), which is the setup used by NCF, SASRec and most of the papers I compare
against. The rating value is kept around in case someone wants to filter on it.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_ml1m(dest: str | Path = "data") -> Path:
    dest = Path(dest)
    target = dest / "ml-1m"
    if (target / "ratings.dat").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    print(f"downloading {ML1M_URL} ...")
    with urllib.request.urlopen(ML1M_URL) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(dest)
    return target


def load_ml1m(root: str | Path = "data/ml-1m", min_rating: int = 0):
    """Returns (ratings, movies) dataframes with the raw MovieLens ids."""
    root = Path(root)
    ratings = pd.read_csv(
        root / "ratings.dat", sep="::", engine="python",
        names=["user", "item", "rating", "ts"],
    )
    movies = pd.read_csv(
        root / "movies.dat", sep="::", engine="python",
        names=["item", "title", "genres"], encoding="latin-1",
    )
    if min_rating > 0:
        ratings = ratings[ratings.rating >= min_rating]
    return ratings, movies


@dataclass
class Split:
    """Leave-one-out split, everything already mapped to contiguous ids."""

    n_users: int
    n_items: int
    train: pd.DataFrame          # user, item, ts
    valid: np.ndarray            # one held-out item per user (second to last)
    test: np.ndarray             # one held-out item per user (last)
    user_ids: np.ndarray         # index -> raw MovieLens user id
    item_ids: np.ndarray         # index -> raw MovieLens item id
    _cache: dict = field(default_factory=dict, repr=False)

    def matrix(self, include_valid: bool = False) -> sp.csr_matrix:
        key = ("X", include_valid)
        if key not in self._cache:
            u, i = self.train.user.values, self.train.item.values
            if include_valid:
                u = np.concatenate([u, np.arange(self.n_users)])
                i = np.concatenate([i, self.valid])
            X = sp.csr_matrix(
                (np.ones(len(u), dtype=np.float32), (u, i)),
                shape=(self.n_users, self.n_items),
            )
            X.data[:] = 1.0  # duplicates shouldn't happen, but just in case
            self._cache[key] = X
        return self._cache[key]

    def sequences(self, include_valid: bool = False) -> list[np.ndarray]:
        """Per-user item sequence ordered by time (needed for SASRec)."""
        key = ("seq", include_valid)
        if key not in self._cache:
            df = self.train.sort_values(["user", "ts"], kind="stable")
            seqs = [g.values for _, g in df.groupby("user", sort=True)["item"]]
            if include_valid:
                seqs = [np.append(s, v) for s, v in zip(seqs, self.valid)]
            self._cache[key] = seqs
        return self._cache[key]


def leave_one_out(ratings: pd.DataFrame, min_user_inter: int = 5,
                  tie_break: str = "file", seed: int = 0) -> Split:
    """Last interaction of every user goes to test, the one before to valid.

    Ties in timestamp are very common in ML-1M: 53% of consecutive ratings of
    a user share the same second, because people rated movies in bulk. With
    tie_break="file" the order inside a tie is the row order of ratings.dat
    (stable sort, what most code does without thinking about it). With
    tie_break="random" ties are shuffled, which is what scripts/tie_ablation.py
    uses to check how much the "sequential" signal depends on that order.
    """
    df = ratings[["user", "item", "ts"]].copy()
    if tie_break == "random":
        rng = np.random.default_rng(seed)
        df["ts"] = df.ts + rng.random(len(df)) * 0.5   # sub-second jitter only
    elif tie_break != "file":
        raise ValueError(f"unknown tie_break {tie_break!r}")
    counts = df.groupby("user").size()
    df = df[df.user.isin(counts[counts >= min_user_inter].index)]

    user_ids, u_idx = np.unique(df.user.values, return_inverse=True)
    item_ids, i_idx = np.unique(df.item.values, return_inverse=True)
    df = pd.DataFrame({"user": u_idx, "item": i_idx, "ts": df.ts.values})
    df = df.sort_values(["user", "ts"], kind="stable").reset_index(drop=True)

    pos_from_end = df.groupby("user").cumcount(ascending=False)
    test = df[pos_from_end == 0].sort_values("user").item.values
    valid = df[pos_from_end == 1].sort_values("user").item.values
    train = df[pos_from_end >= 2].reset_index(drop=True)

    return Split(
        n_users=len(user_ids), n_items=len(item_ids), train=train,
        valid=valid, test=test, user_ids=user_ids, item_ids=item_ids,
    )


def genre_matrix(split: Split, movies: pd.DataFrame) -> tuple[sp.csr_matrix, list[str]]:
    """Binary item x genre matrix aligned with split.item_ids."""
    m = movies.set_index("item").loc[split.item_ids]
    genres = sorted({g for gs in m.genres for g in gs.split("|")})
    col = {g: k for k, g in enumerate(genres)}
    rows, cols = [], []
    for r, gs in enumerate(m.genres):
        for g in gs.split("|"):
            rows.append(r)
            cols.append(col[g])
    G = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(split.n_items, len(genres)))
    return G, genres
