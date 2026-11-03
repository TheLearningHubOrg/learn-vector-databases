"""
A small, readable vector search engine used by every stage of the guide.

Implements:
- Distance metrics (Euclidean L2, squared L2, cosine, dot product, Manhattan L1, Hamming).
- Exact kNN brute-force search (the ground truth for recall measurements).
- Inverted File (IVF) index with k-means partitioning and nprobe tuning.
- Hierarchical Navigable Small World (HNSW) graph with the neighbour-selection
  heuristic and filter-aware traversal.
- Scalar quantization (SQ8, per-dimension ranges with quantile clipping).
- Product quantization (PQ) with asymmetric distance computation (ADC).
- 1-bit binary quantization (BQ) with XOR + popcount Hamming distance.
- Oversampled search with full-precision rescoring.
- A multi-tenant store that keeps one index per tenant.

Everything is pure Python on purpose: the code is meant to be read next to the
README, not to compete with FAISS, hnswlib or a real database.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Vector = Sequence[float]
Predicate = Callable[[Dict[str, Any]], bool]


class DistanceMetric(str, Enum):
    EUCLIDEAN = "EUCLIDEAN"  # L2 distance (lower is closer)
    SQUARED_EUCLIDEAN = "SQUARED_EUCLIDEAN"  # L2 without the square root, same ranking
    COSINE = "COSINE"  # Cosine distance 1 - cos(theta) (lower is closer)
    DOT_PRODUCT = "DOT_PRODUCT"  # Negative inner product so that lower is closer
    MANHATTAN = "MANHATTAN"  # L1 distance
    HAMMING = "HAMMING"  # Count of differing bits on 0/1 vectors


def dot(a: Vector, b: Vector) -> float:
    """Inner product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b))


def l2_norm(vector: Vector) -> float:
    """Euclidean length of a vector."""
    return math.sqrt(sum(x * x for x in vector))


def l2_normalize(vector: Vector) -> List[float]:
    """Scale a vector to unit length. The zero vector stays the zero vector."""
    norm = l2_norm(vector)
    if norm == 0.0 or math.isnan(norm):
        return [0.0] * len(vector)
    return [x / norm for x in vector]


def calculate_distance(a: Vector, b: Vector, metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> float:
    """Distance between two vectors under `metric`. Lower always means closer."""
    if len(a) != len(b):
        raise ValueError(f"Dimension mismatch: {len(a)} != {len(b)}")

    if metric == DistanceMetric.EUCLIDEAN:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    if metric == DistanceMetric.SQUARED_EUCLIDEAN:
        return sum((x - y) ** 2 for x, y in zip(a, b))
    if metric == DistanceMetric.COSINE:
        norm_a = l2_norm(a)
        norm_b = l2_norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 1.0
        similarity = dot(a, b) / (norm_a * norm_b)
        similarity = max(-1.0, min(1.0, similarity))
        return 1.0 - similarity
    if metric == DistanceMetric.DOT_PRODUCT:
        return -dot(a, b)
    if metric == DistanceMetric.MANHATTAN:
        return sum(abs(x - y) for x, y in zip(a, b))
    if metric == DistanceMetric.HAMMING:
        return float(sum(1 for x, y in zip(a, b) if (x >= 0.5) != (y >= 0.5)))
    raise ValueError(f"Unsupported metric: {metric}")


def sparse_dot(a: Dict[int, float], b: Dict[int, float]) -> float:
    """Dot product of two sparse vectors stored as {dimension: weight}.

    Only dimensions present in both vectors contribute, so the cost depends on
    the number of non-zero entries, not on the vocabulary size.
    """
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b[dim] for dim, weight in a.items() if dim in b)


@dataclass
class VectorItem:
    """A stored record: unique id, embedding and a JSON-like payload."""

    id: str
    vector: List[float]
    payload: Dict[str, Any] = field(default_factory=dict)

    @property
    def dimensions(self) -> int:
        return len(self.vector)


SearchResult = List[Tuple[VectorItem, float]]


def recall_at_k(approximate: SearchResult, exact: SearchResult, k: int) -> float:
    """Fraction of the true top-k ids that the approximate search returned."""
    if k <= 0:
        raise ValueError("k must be positive")
    truth = {item.id for item, _ in exact[:k]}
    if not truth:
        return 1.0
    found = {item.id for item, _ in approximate[:k]}
    return len(truth & found) / len(truth)


class ExactKNNIndex:
    """Brute-force k-nearest-neighbour search: 100% recall, O(N * D) per query."""

    def __init__(self, metric: DistanceMetric = DistanceMetric.EUCLIDEAN) -> None:
        self.metric = metric
        self.items: Dict[str, VectorItem] = {}

    def add(self, item: VectorItem) -> None:
        self.items[item.id] = item

    def add_batch(self, items: Iterable[VectorItem]) -> None:
        for item in items:
            self.add(item)

    def search(
        self,
        query: Vector,
        k: int = 5,
        filter_predicate: Optional[Predicate] = None,
    ) -> SearchResult:
        """Score every stored vector, keep the k smallest distances."""
        scored = (
            (item, calculate_distance(query, item.vector, self.metric))
            for item in self.items.values()
            if filter_predicate is None or filter_predicate(item.payload)
        )
        return heapq.nsmallest(k, scored, key=lambda pair: pair[1])

    def __len__(self) -> int:
        return len(self.items)


class IVFIndex:
    """Inverted File index: k-means centroids plus one posting list per centroid.

    A query scores the centroids first and then scans only the `nprobe`
    closest posting lists.
    """

    def __init__(
        self,
        nlist: int = 8,
        nprobe: int = 2,
        metric: DistanceMetric = DistanceMetric.EUCLIDEAN,
        seed: int = 0,
    ) -> None:
        self.nlist = nlist
        self.nprobe = nprobe
        self.metric = metric
        self.rng = random.Random(seed)
        self.centroids: List[List[float]] = []
        self.inverted_lists: Dict[int, List[VectorItem]] = {}
        self.is_trained = False

    def _nearest_centroid(self, vector: Vector) -> int:
        return min(
            range(len(self.centroids)),
            key=lambda c: calculate_distance(vector, self.centroids[c], self.metric),
        )

    def train_and_build(self, items: List[VectorItem], iterations: int = 15) -> None:
        """Run Lloyd's k-means on the items, then fill the posting lists."""
        if not items:
            return

        k = min(self.nlist, len(items))
        dim = items[0].dimensions
        self.centroids = [list(it.vector) for it in self.rng.sample(items, k)]

        for _ in range(iterations):
            sums = [[0.0] * dim for _ in range(k)]
            counts = [0] * k
            for item in items:
                c = self._nearest_centroid(item.vector)
                counts[c] += 1
                for d, value in enumerate(item.vector):
                    sums[c][d] += value
            for c in range(k):
                if counts[c]:  # an empty cluster keeps its previous centroid
                    self.centroids[c] = [s / counts[c] for s in sums[c]]

        self.inverted_lists = {c: [] for c in range(k)}
        for item in items:
            self.inverted_lists[self._nearest_centroid(item.vector)].append(item)
        self.is_trained = True

    def search(
        self,
        query: Vector,
        k: int = 5,
        nprobe: Optional[int] = None,
        filter_predicate: Optional[Predicate] = None,
    ) -> SearchResult:
        """Scan the posting lists of the `nprobe` centroids closest to the query."""
        if not self.is_trained or not self.centroids:
            return []

        probes = max(1, min(nprobe if nprobe is not None else self.nprobe, len(self.centroids)))
        ranked = sorted(
            range(len(self.centroids)),
            key=lambda c: calculate_distance(query, self.centroids[c], self.metric),
        )
        scored = (
            (item, calculate_distance(query, item.vector, self.metric))
            for c in ranked[:probes]
            for item in self.inverted_lists.get(c, [])
            if filter_predicate is None or filter_predicate(item.payload)
        )
        return heapq.nsmallest(k, scored, key=lambda pair: pair[1])


class HNSWIndex:
    """Hierarchical Navigable Small World graph.

    - Each node gets a random top layer; P(level >= l) = M ** -l.
    - Upper layers are sparse "express lanes", layer 0 holds every node.
    - Inserts and queries descend greedily, then run a beam search of width ef.
    - New edges are chosen with the diversity heuristic from the HNSW paper.
    - Filtered queries traverse every node but only admit matching nodes to
      the result set, so a selective filter does not empty the result list.
    """

    def __init__(
        self,
        dimensions: int,
        metric: DistanceMetric = DistanceMetric.EUCLIDEAN,
        M: int = 16,
        M0: Optional[int] = None,
        ef_construction: int = 64,
        ef_search: int = 32,
        seed: int = 0,
    ) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dimensions = dimensions
        self.metric = metric
        self.M = M
        self.M0 = M0 if M0 is not None else M * 2
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.mL = 1.0 / math.log(M)
        self.rng = random.Random(seed)

        self.items: Dict[str, VectorItem] = {}
        self.node_levels: Dict[str, int] = {}
        # graph[level][node_id] -> neighbour ids on that level
        self.graph: Dict[int, Dict[str, List[str]]] = {}
        self.enter_point: Optional[str] = None
        self.max_level = -1

    def _distance(self, query: Vector, node_id: str) -> float:
        return calculate_distance(query, self.items[node_id].vector, self.metric)

    def _random_level(self) -> int:
        """Draw floor(-ln(U) * mL): geometric with ratio 1/M, capped at 16."""
        u = 1.0 - self.rng.random()  # in (0, 1], avoids log(0)
        return min(int(-math.log(u) * self.mL), 16)

    def _greedy_descend(self, query: Vector, entry: str, top: int, bottom: int) -> str:
        """Walk downhill on each layer from `top` to `bottom` (inclusive), ef = 1."""
        current, current_dist = entry, self._distance(query, entry)
        for level in range(top, bottom - 1, -1):
            improved = True
            while improved:
                improved = False
                for neighbour in self.graph.get(level, {}).get(current, []):
                    d = self._distance(query, neighbour)
                    if d < current_dist:
                        current, current_dist, improved = neighbour, d, True
        return current

    def _search_layer(
        self,
        query: Vector,
        entry_points: List[str],
        ef: int,
        level: int,
        accept: Optional[Callable[[str], bool]] = None,
    ) -> List[Tuple[float, str]]:
        """Beam search on one layer. Returns up to ef (distance, id) pairs, closest first.

        `candidates` is a min-heap of nodes still to expand. `results` is a
        max-heap (negated distances) of the best ef nodes that pass `accept`.
        Nodes that fail `accept` are still expanded: they act as bridges.
        """
        visited: Set[str] = set(entry_points)
        candidates: List[Tuple[float, str]] = []
        results: List[Tuple[float, str]] = []
        for ep in entry_points:
            d = self._distance(query, ep)
            heapq.heappush(candidates, (d, ep))
            if accept is None or accept(ep):
                heapq.heappush(results, (-d, ep))

        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(results) >= ef and dist > -results[0][0]:
                break  # every remaining candidate is worse than the worst result
            for neighbour in self.graph.get(level, {}).get(node, []):
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                d = self._distance(query, neighbour)
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, neighbour))
                    if accept is None or accept(neighbour):
                        heapq.heappush(results, (-d, neighbour))
                        if len(results) > ef:
                            heapq.heappop(results)
        return sorted((-neg, node) for neg, node in results)

    def _select_neighbours(self, candidates: List[Tuple[float, str]], m: int) -> List[str]:
        """Diversity heuristic: keep a candidate only if it is closer to the new
        node than to every neighbour already kept. Fill up with the nearest
        leftovers so that sparse regions still get m edges."""
        selected: List[str] = []
        skipped: List[str] = []
        for dist, cand in candidates:  # already sorted by distance
            if len(selected) >= m:
                break
            cand_vec = self.items[cand].vector
            if all(dist < self._distance(cand_vec, kept) for kept in selected):
                selected.append(cand)
            else:
                skipped.append(cand)
        for cand in skipped:
            if len(selected) >= m:
                break
            selected.append(cand)
        return selected

    def add(self, item: VectorItem) -> None:
        """Insert one item into every layer from its random level down to 0."""
        if item.dimensions != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {item.dimensions}")
        if item.id in self.items:
            raise ValueError(f"Duplicate id {item.id!r}; delete it first (HNSW has no in-place update)")

        node = item.id
        self.items[node] = item
        level = self._random_level()
        self.node_levels[node] = level

        if self.enter_point is None:
            self.enter_point, self.max_level = node, level
            for lc in range(level + 1):
                self.graph.setdefault(lc, {})[node] = []
            return

        entry = self.enter_point
        if self.max_level > level:
            entry = self._greedy_descend(item.vector, entry, self.max_level, level + 1)

        entry_points = [entry]
        for lc in range(min(self.max_level, level), -1, -1):
            layer = self.graph.setdefault(lc, {})
            m_max = self.M0 if lc == 0 else self.M
            found = self._search_layer(item.vector, entry_points, self.ef_construction, lc)
            neighbours = self._select_neighbours(found, self.M)
            layer[node] = list(neighbours)
            for nb in neighbours:  # edges are bidirectional
                links = layer.setdefault(nb, [])
                links.append(node)
                if len(links) > m_max:  # shrink the neighbour's list with the same heuristic
                    nb_vec = self.items[nb].vector
                    ranked = sorted((self._distance(nb_vec, x), x) for x in links)
                    layer[nb] = self._select_neighbours(ranked, m_max)
            entry_points = [n for _, n in found]

        if level > self.max_level:
            for lc in range(self.max_level + 1, level + 1):
                self.graph.setdefault(lc, {})[node] = []
            self.max_level, self.enter_point = level, node

    def search(
        self,
        query: Vector,
        k: int = 5,
        ef_search: Optional[int] = None,
        filter_predicate: Optional[Predicate] = None,
    ) -> SearchResult:
        """Return the k nearest items, optionally restricted by a payload filter.

        The filter is applied during the layer-0 traversal (not after it), so
        non-matching nodes route the search but never occupy a result slot.
        """
        if self.enter_point is None:
            return []
        ef = max(k, ef_search if ef_search is not None else self.ef_search)
        entry = self._greedy_descend(query, self.enter_point, self.max_level, 1)

        accept = None
        if filter_predicate is not None:
            accept = lambda node_id: filter_predicate(self.items[node_id].payload)  # noqa: E731

        found = self._search_layer(query, [entry], ef, level=0, accept=accept)
        return [(self.items[n], d) for d, n in found[:k]]

    def __len__(self) -> int:
        return len(self.items)


class ScalarQuantizer:
    """SQ8: map each dimension's [low, high] range onto the integers 0..255.

    Ranges are learned per dimension. `quantile` < 1 clips outliers: with
    quantile=0.99 the range spans the 0.5th to the 99.5th percentile.
    """

    def __init__(self, quantile: float = 1.0) -> None:
        if not 0.5 < quantile <= 1.0:
            raise ValueError("quantile must be in (0.5, 1.0]")
        self.quantile = quantile
        self.lows: List[float] = []
        self.highs: List[float] = []
        self.is_fitted = False

    @staticmethod
    def _percentile(sorted_values: List[float], q: float) -> float:
        idx = q * (len(sorted_values) - 1)
        lo, hi = math.floor(idx), math.ceil(idx)
        return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo)

    def fit(self, vectors: List[List[float]]) -> None:
        """Learn the per-dimension range from a training sample."""
        if not vectors:
            return
        tail = (1.0 - self.quantile) / 2.0
        self.lows, self.highs = [], []
        for column in zip(*vectors):
            values = sorted(column)
            self.lows.append(self._percentile(values, tail))
            self.highs.append(self._percentile(values, 1.0 - tail))
        self.is_fitted = True

    def quantize(self, vector: Vector) -> List[int]:
        """FP32 -> uint8 codes, clamping values outside the learned range."""
        if not self.is_fitted:
            raise RuntimeError("ScalarQuantizer must be fitted before quantizing")
        codes = []
        for x, lo, hi in zip(vector, self.lows, self.highs):
            span = hi - lo
            q = 0 if span == 0 else round((x - lo) / span * 255)
            codes.append(max(0, min(255, q)))
        return codes

    def dequantize(self, codes: Sequence[int]) -> List[float]:
        """uint8 codes -> approximate FP32 values (bucket centres)."""
        if not self.is_fitted:
            raise RuntimeError("ScalarQuantizer must be fitted before dequantizing")
        return [lo + q * (hi - lo) / 255 for q, lo, hi in zip(codes, self.lows, self.highs)]

    @staticmethod
    def calculate_ram_savings(vector_count: int, dimensions: int) -> Dict[str, float]:
        """Raw vector memory before and after SQ8 (ignores the 2 * D range floats)."""
        fp32_bytes = vector_count * dimensions * 4
        sq8_bytes = vector_count * dimensions
        return {
            "fp32_mb": round(fp32_bytes / (1024 * 1024), 2),
            "sq8_mb": round(sq8_bytes / (1024 * 1024), 2),
            "compression_ratio": 4.0,
            "savings_percentage": 75.0,
        }


def _kmeans(points: List[List[float]], k: int, iterations: int, rng: random.Random) -> List[List[float]]:
    """Plain Lloyd's k-means with squared L2, used to train PQ codebooks."""
    centroids = [list(p) for p in rng.sample(points, k)]
    dim = len(points[0])
    for _ in range(iterations):
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p in points:
            c = min(range(k), key=lambda j: calculate_distance(p, centroids[j], DistanceMetric.SQUARED_EUCLIDEAN))
            counts[c] += 1
            for d, value in enumerate(p):
                sums[c][d] += value
        for c in range(k):
            if counts[c]:
                centroids[c] = [s / counts[c] for s in sums[c]]
    return centroids


class ProductQuantizer:
    """Product quantization with asymmetric distance computation (ADC).

    The vector is cut into `m` sub-vectors; each sub-space gets its own
    k-means codebook of `ks` centroids, so one code is log2(ks) bits. With
    ks = 256 a D-dimensional FP32 vector shrinks from 4 * D bytes to m bytes.
    """

    def __init__(self, dimensions: int, m: int, ks: int = 256, seed: int = 0) -> None:
        if dimensions % m:
            raise ValueError(f"dimensions ({dimensions}) must be divisible by m ({m})")
        if not 2 <= ks <= 256:
            raise ValueError("ks must be between 2 and 256 so one code fits in a byte")
        self.dimensions = dimensions
        self.m = m
        self.ks = ks
        self.sub_dim = dimensions // m
        self.rng = random.Random(seed)
        self.codebooks: List[List[List[float]]] = []  # [m][ks][sub_dim]

    def _sub(self, vector: Vector, j: int) -> List[float]:
        return list(vector[j * self.sub_dim:(j + 1) * self.sub_dim])

    def fit(self, vectors: List[List[float]], iterations: int = 10) -> None:
        """Train one codebook per sub-space. Needs at least ks training vectors."""
        if len(vectors) < self.ks:
            raise ValueError(f"need at least ks={self.ks} training vectors, got {len(vectors)}")
        self.codebooks = [
            _kmeans([self._sub(v, j) for v in vectors], self.ks, iterations, self.rng)
            for j in range(self.m)
        ]

    def encode(self, vector: Vector) -> bytes:
        """Replace each sub-vector with the index of its nearest centroid."""
        if not self.codebooks:
            raise RuntimeError("ProductQuantizer must be fitted before encoding")
        codes = []
        for j in range(self.m):
            sub = self._sub(vector, j)
            book = self.codebooks[j]
            codes.append(min(range(self.ks), key=lambda c: calculate_distance(sub, book[c], DistanceMetric.SQUARED_EUCLIDEAN)))
        return bytes(codes)

    def decode(self, codes: bytes) -> List[float]:
        """Concatenate the chosen centroids: the lossy reconstruction."""
        out: List[float] = []
        for j, c in enumerate(codes):
            out.extend(self.codebooks[j][c])
        return out

    def distance_table(self, query: Vector) -> List[List[float]]:
        """m x ks table of squared distances from each query sub-vector to every centroid."""
        return [
            [calculate_distance(self._sub(query, j), centroid, DistanceMetric.SQUARED_EUCLIDEAN) for centroid in self.codebooks[j]]
            for j in range(self.m)
        ]

    @staticmethod
    def adc_distance(table: List[List[float]], codes: bytes) -> float:
        """Approximate squared L2: m table lookups and additions, no multiplications."""
        return sum(table[j][c] for j, c in enumerate(codes))


class BinaryQuantizer:
    """1-bit quantization: keep only the sign of each dimension.

    Bits are packed into one Python int; Hamming distance is XOR + popcount.
    """

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    def quantize_to_bits(self, vector: Vector) -> int:
        """Bit i is 1 when dimension i is >= 0."""
        packed = 0
        for i, val in enumerate(vector):
            if val >= 0.0:
                packed |= 1 << i
        return packed

    def hamming_distance(self, packed_a: int, packed_b: int) -> int:
        """Number of differing bits (int.bit_count compiles to POPCNT where available)."""
        return (packed_a ^ packed_b).bit_count()

    @staticmethod
    def calculate_ram_savings(vector_count: int, dimensions: int) -> Dict[str, float]:
        """Raw vector memory before and after packing one bit per dimension."""
        fp32_bytes = vector_count * dimensions * 4
        bq_bytes = vector_count * math.ceil(dimensions / 8)
        ratio = fp32_bytes / bq_bytes if bq_bytes > 0 else 32.0
        savings = (1.0 - (bq_bytes / fp32_bytes)) * 100.0 if fp32_bytes > 0 else 0.0
        return {
            "fp32_mb": round(fp32_bytes / (1024 * 1024), 2),
            "bq_mb": round(bq_bytes / (1024 * 1024), 2),
            "compression_ratio": round(ratio, 1),
            "savings_percentage": round(savings, 1),
        }


def binary_search_with_rescore(
    items: List[VectorItem],
    query: Vector,
    k: int,
    oversampling: float = 4.0,
    metric: DistanceMetric = DistanceMetric.COSINE,
) -> SearchResult:
    """Two-phase search: rank by Hamming distance on 1-bit codes, keep
    k * oversampling candidates, then rescore those with full-precision vectors.

    Real engines keep the codes in RAM and read the originals from disk only
    for the shortlist; here both live in memory so the logic stays visible.
    """
    if not items:
        return []
    bq = BinaryQuantizer(len(query))
    q_bits = bq.quantize_to_bits(query)
    shortlist_size = max(k, int(math.ceil(k * oversampling)))
    shortlist = heapq.nsmallest(
        shortlist_size,
        items,
        key=lambda it: bq.hamming_distance(q_bits, bq.quantize_to_bits(it.vector)),
    )
    rescored = ((it, calculate_distance(query, it.vector, metric)) for it in shortlist)
    return heapq.nsmallest(k, rescored, key=lambda pair: pair[1])


class MultiTenantVectorStore:
    """One HNSW index per tenant: hard isolation, simple deletes, poor density.

    Stage 5 compares this with a shared collection filtered by tenant_id.
    """

    def __init__(self, dimensions: int, metric: DistanceMetric = DistanceMetric.COSINE) -> None:
        self.dimensions = dimensions
        self.metric = metric
        self.tenants: Dict[str, HNSWIndex] = {}

    def get_or_create_tenant(self, tenant_id: str) -> HNSWIndex:
        if tenant_id not in self.tenants:
            self.tenants[tenant_id] = HNSWIndex(
                dimensions=self.dimensions,
                metric=self.metric,
                M=16,
                ef_construction=64,
                ef_search=32,
            )
        return self.tenants[tenant_id]

    def insert(self, tenant_id: str, item: VectorItem) -> None:
        self.get_or_create_tenant(tenant_id).add(item)

    def search(
        self,
        tenant_id: str,
        query: Vector,
        k: int = 5,
        filter_predicate: Optional[Predicate] = None,
    ) -> SearchResult:
        """Search only inside the tenant's own index; unknown tenants get []."""
        index = self.tenants.get(tenant_id)
        if index is None:
            return []
        return index.search(query, k=k, filter_predicate=filter_predicate)
