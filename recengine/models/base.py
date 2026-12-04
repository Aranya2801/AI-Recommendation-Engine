from __future__ import annotations

import numpy as np


class Recommender:
    """Every model implements fit() and score().

    fit(split, include_valid) trains on the train part of the split (plus the
    validation item of each user when include_valid=True, used for the final
    test run). score(users) returns an (len(users), n_items) array; higher is
    better. Masking of already-seen items happens in evaluate(), not here.
    """

    name = "base"

    def fit(self, split, include_valid: bool = False):
        raise NotImplementedError

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        params = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        return f"{type(self).__name__}({params})"
