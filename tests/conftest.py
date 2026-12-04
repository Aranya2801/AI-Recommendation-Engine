import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def toy():
    """Two taste groups: users 1-40 watch items 1-20, users 41-80 items 21-40.

    Small enough for every model to train in a second, structured enough that
    a working CF model should beat popularity on it.
    """
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 81):
        lo = 1 if u <= 40 else 21
        items = rng.choice(np.arange(lo, lo + 20), size=12, replace=False)
        for t, i in enumerate(items):
            rows.append((u, int(i), int(rng.integers(1, 6)), 1_000 + t))
    ratings = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    movies = pd.DataFrame({
        "item": np.arange(1, 41),
        "title": [f"Movie {i}" for i in range(1, 41)],
        "genres": ["Drama|Comedy" if i <= 20 else "Action" for i in range(1, 41)],
    })
    return ratings, movies


@pytest.fixture(scope="session")
def toy_split(toy):
    from recengine.data import leave_one_out
    return leave_one_out(toy[0])
