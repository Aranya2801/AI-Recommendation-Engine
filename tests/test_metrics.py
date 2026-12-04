import numpy as np
import pytest

from recengine import metrics as M


def test_rank_simple():
    scores = np.array([[0.1, 0.9, 0.5, 0.3]])
    assert M.rank_of_target(scores, np.array([1]))[0] == 0
    assert M.rank_of_target(scores, np.array([0]))[0] == 3


def test_rank_ties_are_split():
    # target tied with two other items, nothing above it -> expected rank 1
    scores = np.array([[1.0, 1.0, 1.0, 0.0]])
    assert M.rank_of_target(scores, np.array([0]))[0] == pytest.approx(1.0)


def test_ndcg_and_hit():
    rank = np.array([0.0, 1.0, 9.0, 10.0])
    assert M.hit_at(rank, 10).tolist() == [1, 1, 1, 0]
    nd = M.ndcg_at(rank, 10)
    assert nd[0] == pytest.approx(1.0)
    assert nd[1] == pytest.approx(1 / np.log2(3))
    assert nd[3] == 0.0


def test_ild_extremes():
    same = np.ones((4, 2))
    orth = np.eye(4)
    top = np.array([[0, 1, 2, 3]])
    assert M.intra_list_diversity(top, same) == pytest.approx(0.0)
    assert M.intra_list_diversity(top, orth) == pytest.approx(1.0)


def test_coverage():
    assert M.coverage(np.array([[0, 1], [1, 2]]), 10) == pytest.approx(0.3)
