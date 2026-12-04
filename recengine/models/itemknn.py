import numpy as np

from .base import Recommender


class ItemKNN(Recommender):
    """Item-based CF with cosine similarity, shrinkage and top-k pruning.

    Same flavour as the ItemKNN baseline in Dacrema et al. (2019). The
    similarity matrix is dense here (3.7k x 3.7k floats is ~55 MB), which is
    fine for ML-1M but would need a sparse version for bigger catalogs.
    """

    name = "ItemKNN"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, split, include_valid=False):
        X = split.matrix(include_valid)
        self._X = X
        co = (X.T @ X).toarray().astype(np.float32)
        norms = np.sqrt(np.diag(co))
        S = co / (np.outer(norms, norms) + self.shrink + 1e-8)
        np.fill_diagonal(S, 0.0)
        if self.k < S.shape[1]:
            # keep only the k most similar neighbours of every item (column-wise)
            drop = np.argpartition(-S, self.k, axis=0)[self.k:, :]
            np.put_along_axis(S, drop, 0.0, axis=0)
        self._S = S
        return self

    def score(self, users):
        return np.asarray(self._X[users] @ self._S)
