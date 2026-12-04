import numpy as np
import scipy.sparse as sp

from .base import Recommender


class ItemMarkov(Recommender):
    """Count-based "what usually comes next" baseline.

    T[i, j] counts how often j directly follows i in the training sequences
    (rows normalised). A user is scored with the transitions out of their last
    `window` items, weighted decay**distance, plus a tiny popularity term so
    items with no transitions still get ordered.

    I added this after seeing how far ahead SASRec was: it tells you how much
    of that gap is just "the order of the last few items" without any
    learning. It is basically the item-to-item part of FPMC (Rendle et al. 2010)
    without the factorisation.
    """

    name = "Markov"

    def __init__(self, window: int = 3, decay: float = 0.8, pop_weight: float = 1e-3):
        self.window = window
        self.decay = decay
        self.pop_weight = pop_weight

    def fit(self, split, include_valid=False):
        seqs = split.sequences(include_valid)
        n = split.n_items
        src = np.concatenate([s[:-1] for s in seqs])
        dst = np.concatenate([s[1:] for s in seqs])
        T = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
        rows = np.asarray(T.sum(1)).ravel()
        self._T = sp.diags(1.0 / np.maximum(rows, 1.0)) @ T
        pop = np.bincount(np.concatenate(seqs), minlength=n).astype(np.float32)
        self._pop = pop / pop.max()
        self._seqs = seqs
        return self

    def score(self, users):
        rows, cols, vals = [], [], []
        for r, u in enumerate(users):
            recent = self._seqs[u][-self.window:][::-1]
            for d, item in enumerate(recent):
                rows.append(r)
                cols.append(item)
                vals.append(self.decay ** d)
        W = sp.csr_matrix((vals, (rows, cols)), shape=(len(users), self._T.shape[0]))
        out = np.asarray((W @ self._T).todense())
        return out + self.pop_weight * self._pop
