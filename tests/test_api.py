import pytest
from fastapi.testclient import TestClient

from recengine.api import Engine, create_app


@pytest.fixture(scope="module")
def client(toy):
    ratings, movies = toy
    return TestClient(create_app(Engine(ratings, movies, l2=10.0)))


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_recommendations_skip_history(client, toy):
    ratings = toy[0]
    r = client.get("/users/3/recommendations?k=5")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 5
    seen = set(ratings[ratings.user == 3].item)
    assert not seen & {it["movie_id"] for it in items}
    # user 3 is in the first taste group, so should get items 1-20
    assert all(it["movie_id"] <= 20 for it in items)


def test_explanations_come_from_history(client, toy):
    ratings = toy[0]
    seen_titles = {f"Movie {i}" for i in ratings[ratings.user == 3].item}
    for it in client.get("/users/3/recommendations?k=3").json()["items"]:
        assert set(it["because_you_watched"]) <= seen_titles


def test_unknown_ids(client):
    assert client.get("/users/9999/recommendations").status_code == 404
    assert client.get("/items/9999/similar").status_code == 404


def test_similar(client):
    items = client.get("/items/1/similar?k=4").json()["items"]
    assert len(items) == 4
    assert all(it["movie_id"] != 1 for it in items)
