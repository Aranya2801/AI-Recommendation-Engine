"""Small HTTP service around the best model (EASE) with explanations and MMR.

    uvicorn recengine.api:app --port 8000
    curl "http://localhost:8000/users/42/recommendations?k=5&diversity=0.3"

EASE was picked for serving because it was the most accurate model in the
benchmark, it is a single matrix (no GPU, no training loop) and its weights
give an explanation for free: B[j, i] says how much having watched j pushes
item i up.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from fastapi import FastAPI, HTTPException, Query

from .models.ease import EASE
from .rerank import mmr, normalize_rows


class Engine:
    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame, l2: float = 250.0):
        self.user_ids, u = np.unique(ratings.user.values, return_inverse=True)
        self.item_ids, i = np.unique(ratings.item.values, return_inverse=True)
        self.u_index = {int(x): k for k, x in enumerate(self.user_ids)}
        self.i_index = {int(x): k for k, x in enumerate(self.item_ids)}
        self.X = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)),
                               shape=(len(self.user_ids), len(self.item_ids)))
        self.X.data[:] = 1.0

        meta = movies.set_index("item").reindex(self.item_ids)
        self.titles = meta.title.fillna("?").tolist()
        self.genres = meta.genres.fillna("").tolist()
        names = sorted({g for gs in self.genres for g in gs.split("|") if g})
        col = {g: k for k, g in enumerate(names)}
        F = np.zeros((len(self.item_ids), max(len(names), 1)))
        for r, gs in enumerate(self.genres):
            for g in filter(None, gs.split("|")):
                F[r, col[g]] = 1.0
        self.feats = normalize_rows(F)

        self.model = EASE(l2=l2).fit_matrix(self.X)

    def item(self, idx: int) -> dict:
        return {"movie_id": int(self.item_ids[idx]), "title": self.titles[idx],
                "genres": self.genres[idx].split("|")}

    def recommend(self, user_id: int, k: int = 10, diversity: float = 0.0, explain: bool = True):
        if user_id not in self.u_index:
            raise KeyError(user_id)
        u = self.u_index[user_id]
        history = self.X[u].indices
        scores = np.asarray(self.X[u] @ self.model.B).ravel().astype(np.float64)
        scores[history] = -np.inf
        pool = min(100, int(np.isfinite(scores).sum()))
        cand = np.argpartition(-scores, pool - 1)[:pool]
        picked = mmr(cand, scores[cand], self.feats, k, lam=1.0 - diversity)
        out = []
        for i in picked:
            rec = self.item(int(i)) | {"score": round(float(scores[i]), 4)}
            if explain:
                rec["because_you_watched"] = [
                    self.titles[j] for j, w in self.model.explain(history, int(i)) if w > 0
                ]
            out.append(rec)
        return out

    def similar(self, movie_id: int, k: int = 10):
        if movie_id not in self.i_index:
            raise KeyError(movie_id)
        i = self.i_index[movie_id]
        # column i of B: how much each other item predicts i, symmetrised a bit
        w = self.model.B[:, i] + self.model.B[i, :]
        w[i] = -np.inf
        top = np.argsort(-w)[:k]
        return [self.item(int(j)) | {"weight": round(float(w[j]), 4)} for j in top]


def create_app(engine: Engine | None = None) -> FastAPI:
    app = FastAPI(title="AI Recommendation Engine", version="0.2.0")
    state = {"engine": engine}

    def get_engine() -> Engine:
        if state["engine"] is None:
            from .data import load_ml1m
            ratings, movies = load_ml1m(os.environ.get("RECENGINE_DATA", "data/ml-1m"))
            state["engine"] = Engine(ratings, movies, float(os.environ.get("RECENGINE_L2", 250)))
        return state["engine"]

    @app.get("/health")
    def health():
        e = state["engine"]
        return {"status": "ok", "loaded": e is not None}

    @app.get("/users/{user_id}/recommendations")
    def recommend(user_id: int, k: int = Query(10, ge=1, le=100),
                  diversity: float = Query(0.0, ge=0.0, le=1.0), explain: bool = True):
        try:
            recs = get_engine().recommend(user_id, k, diversity, explain)
        except KeyError:
            raise HTTPException(404, f"unknown user {user_id}")
        return {"user_id": user_id, "diversity": diversity, "items": recs}

    @app.get("/items/{movie_id}/similar")
    def similar(movie_id: int, k: int = Query(10, ge=1, le=100)):
        try:
            return {"movie_id": movie_id, "items": get_engine().similar(movie_id, k)}
        except KeyError:
            raise HTTPException(404, f"unknown movie {movie_id}")

    return app


app = create_app()
