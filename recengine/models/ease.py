import numpy as np

from .base import Recommender


class EASE(Recommender):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

    Closed form: B = I - P * diagMat(1 / diag(P)) with P = (X'X + lambda*I)^-1,
    then zero the diagonal. One matrix inverse of size n_items, no training loop.
    """

    name = "EASE"

    def __init__(self, l2: float = 500.0):
        self.l2 = l2

    def fit(self, split, include_valid=False):
        return self.fit_matrix(split.matrix(include_valid))

    def fit_matrix(self, X):
        self._X = X
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.l2
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype(np.float32)
        return self

    def score(self, users):
        return np.asarray(self._X[users] @ self.B)

    def explain(self, user_items: np.ndarray, item: int, top: int = 3):
        """Which history items pushed `item` up the most (B[j, item] for j in history)."""
        contrib = self.B[user_items, item]
        order = np.argsort(-contrib)[:top]
        return [(int(user_items[j]), float(contrib[j])) for j in order]
