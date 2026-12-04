import numpy as np

from recengine.data import genre_matrix


def test_split_shapes(toy_split):
    s = toy_split
    assert s.n_users == 80 and s.n_items == 40
    assert len(s.valid) == len(s.test) == s.n_users
    assert len(s.train) == 80 * 10


def test_no_leakage(toy_split):
    X = toy_split.matrix()
    for u in range(toy_split.n_users):
        hist = set(X[u].indices)
        assert toy_split.valid[u] not in hist
        assert toy_split.test[u] not in hist


def test_test_item_is_latest(toy, toy_split):
    ratings = toy[0]
    for u_idx in [0, 17, 79]:
        raw_u = toy_split.user_ids[u_idx]
        last = ratings[ratings.user == raw_u].sort_values("ts").item.iloc[-1]
        assert toy_split.item_ids[toy_split.test[u_idx]] == last


def test_sequences_match_matrix(toy_split):
    seqs = toy_split.sequences(include_valid=True)
    Xv = toy_split.matrix(include_valid=True)
    for u in range(toy_split.n_users):
        assert set(seqs[u]) == set(Xv[u].indices)
        assert seqs[u][-1] == toy_split.valid[u]


def test_genre_matrix(toy, toy_split):
    G, names = genre_matrix(toy_split, toy[1])
    assert names == ["Action", "Comedy", "Drama"]
    assert np.all(np.asarray(G.sum(1)).ravel() >= 1)
