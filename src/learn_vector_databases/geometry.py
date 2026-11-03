"""
Stage 1-3 helpers that back the README exercises.

- distance_contrast: measures the curse of dimensionality on random data.
- RandomHyperplaneLSH: locality-sensitive hashing for cosine similarity.
- estimate_memory: back-of-the-envelope RAM sizing for an HNSW collection.

Pure Python, no third-party dependencies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .vectordb import DistanceMetric, calculate_distance


def distance_contrast(dimensions: int, points: int = 500, seed: int = 7) -> float:
    """Relative contrast (d_max - d_min) / d_min from one random query to
    `points` random vectors drawn uniformly from the unit cube.

    The value shrinks as `dimensions` grows: nearest and farthest neighbours
    end up at almost the same distance, which is why space-partitioning trees
    stop pruning in high dimensions.
    """
    if dimensions < 1 or points < 2:
        raise ValueError("need dimensions >= 1 and points >= 2")
    rng = random.Random(seed)
    query = [rng.random() for _ in range(dimensions)]
    dists = [
        calculate_distance(query, [rng.random() for _ in range(dimensions)], DistanceMetric.EUCLIDEAN)
        for _ in range(points)
    ]
    nearest = min(dists)
    return (max(dists) - nearest) / nearest


class RandomHyperplaneLSH:
    """Signed random projections (SimHash) for cosine similarity.

    Each of the `bits` hyperplanes contributes one bit: 1 if the vector lies on
    the positive side. Two vectors at angle theta agree on a bit with
    probability 1 - theta / pi, so similar vectors tend to share buckets.
    """

    def __init__(self, dimensions: int, bits: int = 16, seed: int = 0) -> None:
        if bits < 1 or bits > 64:
            raise ValueError("bits must be between 1 and 64")
        rng = random.Random(seed)
        self.dimensions = dimensions
        self.planes = [[rng.gauss(0.0, 1.0) for _ in range(dimensions)] for _ in range(bits)]
        self.buckets: Dict[int, List[str]] = {}

    def signature(self, vector: Sequence[float]) -> int:
        if len(vector) != self.dimensions:
            raise ValueError(f"expected {self.dimensions} dimensions, got {len(vector)}")
        sig = 0
        for i, plane in enumerate(self.planes):
            if sum(p * v for p, v in zip(plane, vector)) >= 0.0:
                sig |= 1 << i
        return sig

    def add(self, item_id: str, vector: Sequence[float]) -> None:
        self.buckets.setdefault(self.signature(vector), []).append(item_id)

    def candidates(self, vector: Sequence[float]) -> List[str]:
        """Ids that landed in the same bucket as `vector` (may be empty)."""
        return list(self.buckets.get(self.signature(vector), []))

    @staticmethod
    def collision_probability(angle_radians: float) -> float:
        """Probability that one hyperplane puts both vectors on the same side."""
        return 1.0 - angle_radians / math.pi


@dataclass(frozen=True)
class MemoryEstimate:
    vectors_bytes: int
    graph_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.vectors_bytes + self.graph_bytes

    @property
    def total_gib(self) -> float:
        return self.total_bytes / 2**30


BYTES_PER_DIMENSION = {"float32": 4.0, "float16": 2.0, "int8": 1.0, "binary": 1 / 8}


def estimate_memory(count: int, dimensions: int, m: int = 16, dtype: str = "float32", id_bytes: int = 4) -> MemoryEstimate:
    """RAM for `count` vectors plus an HNSW layer-0 graph with 2*m links each.

    Upper layers add roughly 1/(m-1) more links and are ignored here; real
    engines also add per-node headers, payloads and allocator slack.
    """
    if dtype not in BYTES_PER_DIMENSION:
        raise ValueError(f"dtype must be one of {sorted(BYTES_PER_DIMENSION)}")
    vectors = math.ceil(count * dimensions * BYTES_PER_DIMENSION[dtype])
    graph = count * 2 * m * id_bytes
    return MemoryEstimate(vectors_bytes=vectors, graph_bytes=graph)
