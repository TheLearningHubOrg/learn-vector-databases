"""HTTP tests for the starter API (app/main.py)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app, collections


@pytest.fixture()
def client():
    collections.clear()
    with TestClient(app) as c:
        yield c
    collections.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_insert_and_search(client, index):
    assert client.put("/collections/docs", json={"dimensions": 3, "index": index}).status_code == 201
    points = [
        {"id": "cat", "vector": [1.0, 0.1, 0.0], "payload": {"lang": "en"}},
        {"id": "kitten", "vector": [0.9, 0.2, 0.0], "payload": {"lang": "fr"}},
        {"id": "car", "vector": [0.0, 0.1, 1.0], "payload": {"lang": "en"}},
    ]
    r = client.put("/collections/docs/points", json={"points": points})
    assert r.json() == {"inserted": 3, "points": 3}

    hits = client.post("/collections/docs/search", json={"vector": [1.0, 0.15, 0.0], "k": 2}).json()
    assert [h["id"] for h in hits] == ["cat", "kitten"]

    filtered = client.post(
        "/collections/docs/search",
        json={"vector": [1.0, 0.15, 0.0], "k": 2, "filter": {"lang": "en"}},
    ).json()
    assert [h["id"] for h in filtered] == ["cat", "car"]


def test_cosine_collections_store_unit_vectors(client):
    client.put("/collections/c", json={"dimensions": 2})
    client.put("/collections/c/points", json={"points": [{"id": "a", "vector": [3.0, 4.0]}]})
    hit = client.post("/collections/c/search", json={"vector": [6.0, 8.0], "k": 1}).json()[0]
    assert hit["distance"] == pytest.approx(0.0, abs=1e-9)


def test_errors(client):
    assert client.get("/collections/missing").status_code == 404
    client.put("/collections/e", json={"dimensions": 2})
    assert client.put("/collections/e", json={"dimensions": 2}).status_code == 409
    bad_dim = client.put("/collections/e/points", json={"points": [{"id": "x", "vector": [1.0]}]})
    assert bad_dim.status_code == 422
    assert client.get("/collections/e").json()["points"] == 0  # nothing half-inserted
    client.put("/collections/e/points", json={"points": [{"id": "x", "vector": [1.0, 0.0]}]})
    dup = client.put("/collections/e/points", json={"points": [{"id": "x", "vector": [1.0, 0.0]}]})
    assert dup.status_code == 409


def test_describe_reports_memory_estimate(client):
    client.put("/collections/m", json={"dimensions": 4, "m": 8})
    client.put(
        "/collections/m/points",
        json={"points": [{"id": str(i), "vector": [float(i), 1.0, 0.0, 0.0]} for i in range(10)]},
    )
    info = client.get("/collections/m").json()
    assert info["points"] == 10
    assert info["estimated_bytes"] == {"vectors": 10 * 4 * 4, "graph": 10 * 2 * 8 * 4}
