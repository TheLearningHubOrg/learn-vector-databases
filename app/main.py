"""HTTP API over the in-memory engine in src/learn_vector_databases.

Run locally:   uvicorn app.main:app --reload
In Docker:     uvicorn app.main:app --host 0.0.0.0 --port 8000

Endpoints
  GET    /health                         liveness probe used by Docker and CI
  PUT    /collections/{name}             create a collection (dimensions, metric, index)
  GET    /collections/{name}             size, settings and a memory estimate
  PUT    /collections/{name}/points      upsert-free bulk insert of points
  POST   /collections/{name}/search      top-k search with an optional equality filter
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.learn_vector_databases.vectordb import (
    DistanceMetric,
    ExactKNNIndex,
    HNSWIndex,
    VectorItem,
    l2_normalize,
)

app = FastAPI(title="learn-vector-databases starter", version="1.0.0")

Index = Union[ExactKNNIndex, HNSWIndex]


class CollectionConfig(BaseModel):
    dimensions: int = Field(gt=0, le=4096)
    metric: DistanceMetric = DistanceMetric.COSINE
    index: Literal["flat", "hnsw"] = "hnsw"
    m: int = Field(default=16, ge=2, le=64)
    ef_construction: int = Field(default=64, ge=8, le=512)


class Point(BaseModel):
    id: str
    vector: List[float]
    payload: Dict[str, Any] = Field(default_factory=dict)


class PointBatch(BaseModel):
    points: List[Point] = Field(min_length=1, max_length=1000)


class SearchRequest(BaseModel):
    vector: List[float]
    k: int = Field(default=5, ge=1, le=100)
    ef_search: Optional[int] = Field(default=None, ge=1, le=1000)
    filter: Dict[str, Any] = Field(default_factory=dict, description="payload key == value, all must match")


class Hit(BaseModel):
    id: str
    distance: float
    payload: Dict[str, Any]


class Collection:
    """One index plus its settings. A lock serialises writes; HNSW inserts mutate shared lists."""

    def __init__(self, config: CollectionConfig) -> None:
        self.config = config
        self.lock = threading.Lock()
        if config.index == "flat":
            self.index: Index = ExactKNNIndex(metric=config.metric)
        else:
            self.index = HNSWIndex(
                dimensions=config.dimensions,
                metric=config.metric,
                M=config.m,
                ef_construction=config.ef_construction,
            )

    def prepare(self, vector: List[float]) -> List[float]:
        if len(vector) != self.config.dimensions:
            raise HTTPException(422, f"expected {self.config.dimensions} dimensions, got {len(vector)}")
        # Normalising at write time makes cosine, dot product and L2 rank identically.
        return l2_normalize(vector) if self.config.metric == DistanceMetric.COSINE else vector


collections: Dict[str, Collection] = {}


def get_collection(name: str) -> Collection:
    collection = collections.get(name)
    if collection is None:
        raise HTTPException(404, f"collection {name!r} does not exist")
    return collection


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.put("/collections/{name}", status_code=201)
def create_collection(name: str, config: CollectionConfig) -> Dict[str, Any]:
    if name in collections:
        raise HTTPException(409, f"collection {name!r} already exists")
    collections[name] = Collection(config)
    return {"name": name, **config.model_dump()}


@app.get("/collections/{name}")
def describe_collection(name: str) -> Dict[str, Any]:
    c = get_collection(name)
    count = len(c.index)
    vector_bytes = count * c.config.dimensions * 4
    # Layer 0 holds up to 2*M neighbour ids per node, 4 bytes each.
    graph_bytes = count * 2 * c.config.m * 4 if c.config.index == "hnsw" else 0
    return {
        "name": name,
        "points": count,
        **c.config.model_dump(),
        "estimated_bytes": {"vectors": vector_bytes, "graph": graph_bytes},
    }


@app.put("/collections/{name}/points")
def insert_points(name: str, batch: PointBatch) -> Dict[str, int]:
    c = get_collection(name)
    with c.lock:
        # Validate the whole batch first so a bad point cannot leave half a batch behind.
        ids = [p.id for p in batch.points]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "duplicate ids inside the batch")
        clash = next((i for i in ids if i in c.index.items), None)
        if clash is not None:
            raise HTTPException(409, f"point {clash!r} already exists")
        items = [VectorItem(p.id, c.prepare(p.vector), p.payload) for p in batch.points]
        for item in items:
            c.index.add(item)
    return {"inserted": len(batch.points), "points": len(c.index)}


@app.post("/collections/{name}/search")
def search(name: str, request: SearchRequest) -> List[Hit]:
    c = get_collection(name)
    query = c.prepare(request.vector)
    predicate = None
    if request.filter:
        wanted = dict(request.filter)
        predicate = lambda payload: all(payload.get(k) == v for k, v in wanted.items())  # noqa: E731
    if isinstance(c.index, HNSWIndex):
        results = c.index.search(query, k=request.k, ef_search=request.ef_search, filter_predicate=predicate)
    else:
        results = c.index.search(query, k=request.k, filter_predicate=predicate)
    return [Hit(id=item.id, distance=round(dist, 6), payload=item.payload) for item, dist in results]
