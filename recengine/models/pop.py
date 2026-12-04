import numpy as np

from .base import Recommender


class MostPopular(Recommender):
    name = "Pop"

    def fit(self, split, include_valid=False):
        X = split.matrix(include_valid)
        self._pop = np.asarray(X.sum(0)).ravel().astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self._pop, (len(users), 1))
