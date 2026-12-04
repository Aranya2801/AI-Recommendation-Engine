import numpy as np

from .base import Recommender


class IALS(Recommender):
    """Implicit ALS (Hu, Koren & Volinsky, ICDM 2008).

    Confidence c_ui = 1 + alpha * r_ui, preference p_ui = 1 for observed pairs.
    Each half-step solves a small (f x f) system per user/item using the usual
    Y'Y + Y'(C_u - I)Y trick, so the cost only depends on the observed entries.
    Rendle et al. (2022, "Revisiting the Performance of iALS") showed this old
    model is still very competitive once it is tuned, which is part of what
    this repo checks.
    """

    name = "iALS"

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0,
                 iters: int = 15, seed: int = 0):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iters = iters
        self.seed = seed

    @staticmethod
    def _half_step(Cui, Y, reg, alpha):
        f = Y.shape[1]
        YtY = Y.T @ Y
        out = np.zeros((Cui.shape[0], f), dtype=np.float64)
        eye = np.eye(f)
        for u in range(Cui.shape[0]):
            lo, hi = Cui.indptr[u], Cui.indptr[u + 1]
            if lo == hi:
                continue
            idx = Cui.indices[lo:hi]
            conf = alpha * Cui.data[lo:hi]          # c_ui - 1
            Yu = Y[idx]
            A = YtY + (Yu.T * conf) @ Yu + reg * eye
            b = Yu.T @ (1.0 + conf)
            out[u] = np.linalg.solve(A, b)
        return out

    def fit(self, split, include_valid=False):
        X = split.matrix(include_valid).astype(np.float64)
        rng = np.random.default_rng(self.seed)
        n_u, n_i = X.shape
        U = rng.normal(0, 0.01, (n_u, self.factors))
        V = rng.normal(0, 0.01, (n_i, self.factors))
        Xt = X.T.tocsr()
        for _ in range(self.iters):
            U = self._half_step(X, V, self.reg, self.alpha)
            V = self._half_step(Xt, U, self.reg, self.alpha)
        self.U, self.V = U.astype(np.float32), V.astype(np.float32)
        return self

    def score(self, users):
        return self.U[users] @ self.V.T
