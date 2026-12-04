import numpy as np
import pytest
import scipy.sparse as sp

from recengine.evaluate import evaluate, sample_negatives
from recengine.models import EASE, MODELS
from recengine.rerank import mmr, normalize_rows

FAST = {
    "Pop": {},
    "ItemKNN": {"k": 10},
    "EASE": {"l2": 10.0},
    "iALS": {"factors": 8, "iters": 3},
    "BPR-MF": {"factors": 8, "epochs": 2, "batch_size": 256},
    "NeuMF": {"gmf_dim": 8, "mlp_dims": (16, 8), "epochs": 2, "batch_size": 256},
    "Markov": {"window": 3},
    "SASRec": {"d": 16, "max_len": 12, "epochs": 2, "batch_size": 32},
}


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_runs(name, toy_split):
    m = MODELS[name](**FAST[name]).fit(toy_split)
    sc = m.score(np.arange(5))
    assert sc.shape == (5, toy_split.n_items)
    assert np.isfinite(sc).all()
    res = evaluate(m, toy_split, "valid")
    assert 0.0 <= res["NDCG@10"] <= 1.0


def test_ease_matches_closed_form():
    rng = np.random.default_rng(1)
    X = sp.csr_matrix((rng.random((30, 8)) < 0.3).astype(np.float32))
    lam = 5.0
    B = EASE(l2=lam).fit_matrix(X).B
    # every column j solves ridge regression of X[:, j] on the other columns
    D = X.toarray().astype(np.float64)
    for j in range(8):
        others = [i for i in range(8) if i != j]
        A = D[:, others]
        w = np.linalg.solve(A.T @ A + lam * np.eye(7), A.T @ D[:, j])
        np.testing.assert_allclose(B[others, j], w, atol=1e-4)
        assert B[j, j] == 0.0


def test_cf_beats_popularity_on_clustered_data(toy_split):
    pop = evaluate(MODELS["Pop"]().fit(toy_split), toy_split, "valid")
    ease = evaluate(EASE(l2=10.0).fit(toy_split), toy_split, "valid")
    assert ease["HR@10"] > pop["HR@10"]


def test_sampled_negatives_are_unseen(toy_split):
    neg = sample_negatives(toy_split, n_neg=9, seed=3)
    Xv = toy_split.matrix(include_valid=True)
    for u in range(toy_split.n_users):
        row = set(Xv[u].indices) | {toy_split.test[u]}
        assert not row & set(neg[u])
        assert len(set(neg[u])) == 9


def test_mmr_lambda_one_keeps_order():
    feats = normalize_rows(np.eye(5))
    cands = np.array([3, 1, 4, 0, 2])
    rel = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    assert mmr(cands, rel, feats, 3, lam=1.0).tolist() == [3, 1, 4]


def test_mmr_spreads_out_duplicates():
    # items 0 and 1 are identical, item 2 is different but a bit less relevant
    feats = normalize_rows(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    cands = np.array([0, 1, 2])
    rel = np.array([1.0, 0.95, 0.9])
    assert mmr(cands, rel, feats, 2, lam=0.5).tolist() == [0, 2]
