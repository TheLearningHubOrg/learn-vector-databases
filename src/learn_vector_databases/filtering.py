"""
Filtered vector search strategies (Stage 5).

Three ways to answer "the k nearest vectors WHERE payload matches":

- post_filter_search: run the ANN search unfiltered, then drop non-matching hits.
- pre_filter_search:  resolve the filter to a set of ids first, then score only those.
- in_graph_search:    walk the HNSW graph, but only admit matching nodes to the results.

PayloadIndex stores one bitmap per (field, value) pair, the way engines keep
keyword and integer payload indexes. Bitmaps are Python ints, so AND / OR are
single big-integer operations and `int.bit_count()` is the cardinality.

`planned_search` picks a strategy from the estimated cardinality, which is what
Qdrant's query planner and PostgreSQL's cost model do in their own ways.

Run:  python -m src.learn_vector_databases.filtering
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from .vectordb import (
    DistanceMetric,
    ExactKNNIndex,
    HNSWIndex,
    SearchResult,
    VectorItem,
    calculate_distance,
    l2_normalize,
    recall_at_k,
)


class CountingHNSW(HNSWIndex):
    """HNSWIndex that counts distance computations, the main cost of a query."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.distance_calls = 0

    def _distance(self, query: Sequence[float], node_id: str) -> float:
        self.distance_calls += 1
        return super()._distance(query, node_id)


class PayloadIndex:
    """Bitmap index over payload fields: (field, value) -> int bitmap of row offsets."""

    def __init__(self) -> None:
        self.offsets: Dict[str, int] = {}
        self.ids: List[str] = []
        self.bitmaps: Dict[Tuple[str, Any], int] = {}

    def add(self, item: VectorItem) -> None:
        if item.id in self.offsets:
            raise ValueError(f"duplicate id {item.id!r}")
        offset = len(self.ids)
        self.offsets[item.id] = offset
        self.ids.append(item.id)
        for field_name, value in item.payload.items():
            key = (field_name, value)
            self.bitmaps[key] = self.bitmaps.get(key, 0) | (1 << offset)

    def eq(self, field_name: str, value: Any) -> int:
        return self.bitmaps.get((field_name, value), 0)

    def any_of(self, field_name: str, values: Sequence[Any]) -> int:
        bitmap = 0
        for value in values:
            bitmap |= self.eq(field_name, value)
        return bitmap

    def match_all(self, conditions: Dict[str, Any]) -> int:
        """AND of equality conditions; an empty dict matches every row."""
        bitmap = (1 << len(self.ids)) - 1
        for field_name, value in conditions.items():
            bitmap &= self.eq(field_name, value)
        return bitmap

    @staticmethod
    def cardinality(bitmap: int) -> int:
        return bitmap.bit_count()

    def iter_ids(self, bitmap: int) -> Iterator[str]:
        while bitmap:
            low = bitmap & -bitmap          # isolate the lowest set bit
            yield self.ids[low.bit_length() - 1]
            bitmap ^= low

    def contains(self, bitmap: int, item_id: str) -> bool:
        return bool(bitmap >> self.offsets[item_id] & 1)


@dataclass
class FilteredResult:
    strategy: str
    hits: SearchResult
    distance_calls: int


def post_filter_search(index: CountingHNSW, query: Sequence[float], k: int, conditions: Dict[str, Any],
                       ef_search: int = 40) -> FilteredResult:
    """Unfiltered ANN for ef_search candidates, then keep the matching ones."""
    index.distance_calls = 0
    candidates = index.search(query, k=ef_search, ef_search=ef_search)
    hits = [(it, d) for it, d in candidates if all(it.payload.get(f) == v for f, v in conditions.items())]
    return FilteredResult("post-filter", hits[:k], index.distance_calls)


def pre_filter_search(index: CountingHNSW, payload_index: PayloadIndex, query: Sequence[float], k: int,
                      conditions: Dict[str, Any]) -> FilteredResult:
    """Resolve the filter with bitmaps, then brute-force only the matching rows."""
    bitmap = payload_index.match_all(conditions)
    scored = [
        (index.items[i], calculate_distance(query, index.items[i].vector, index.metric))
        for i in payload_index.iter_ids(bitmap)
    ]
    scored.sort(key=lambda pair: pair[1])
    return FilteredResult("pre-filter", scored[:k], len(scored))


def in_graph_search(index: CountingHNSW, payload_index: PayloadIndex, query: Sequence[float], k: int,
                    conditions: Dict[str, Any], ef_search: int = 40) -> FilteredResult:
    """Filter during traversal: non-matching nodes route the search but never become results."""
    bitmap = payload_index.match_all(conditions)
    index.distance_calls = 0
    entry = index._greedy_descend(query, index.enter_point, index.max_level, 1)
    found = index._search_layer(query, [entry], max(k, ef_search), level=0,
                                accept=lambda node: payload_index.contains(bitmap, node))
    hits = [(index.items[n], d) for d, n in found[:k]]
    return FilteredResult("in-graph", hits, index.distance_calls)


def planned_search(index: CountingHNSW, payload_index: PayloadIndex, query: Sequence[float], k: int,
                   conditions: Dict[str, Any], ef_search: int = 40, brute_force_below: int = 200) -> FilteredResult:
    """Pick a strategy from the filter's cardinality, like a query planner.

    Few matches: brute force over them is cheaper than a graph walk and exact.
    Many matches: the graph is well connected inside the filter, so walk it.
    """
    matches = PayloadIndex.cardinality(payload_index.match_all(conditions))
    if matches <= brute_force_below:
        result = pre_filter_search(index, payload_index, query, k, conditions)
    else:
        result = in_graph_search(index, payload_index, query, k, conditions, ef_search)
    result.strategy = f"planned->{result.strategy}"
    return result


def build_dataset(points: int = 2000, dims: int = 32, seed: int = 11) -> List[VectorItem]:
    """Clustered unit vectors; payload `bucket` is uniform in 0..99 so `bucket < s` selects s%."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 1) for _ in range(dims)] for _ in range(16)]
    items = []
    for i in range(points):
        c = rng.choice(centers)
        vec = l2_normalize([x + rng.gauss(0, 0.4) for x in c])
        items.append(VectorItem(f"p{i}", vec, {"bucket": rng.randrange(100), "tenant": f"t{i % 50}"}))
    return items


def selectivity_report(points: int = 2000, dims: int = 32, queries: int = 25, k: int = 10,
                       ef_search: int = 40, seed: int = 11) -> List[Dict[str, Any]]:
    """Recall@k and distance computations per strategy for filters matching 50%, 10%, 2% and 0.5%."""
    items = build_dataset(points, dims, seed)
    hnsw = CountingHNSW(dimensions=dims, metric=DistanceMetric.COSINE, M=16, ef_construction=64, seed=seed)
    exact = ExactKNNIndex(metric=DistanceMetric.COSINE)
    for it in items:
        hnsw.add(it)
        exact.add(it)
    # Tag rows so that each selectivity is one equality condition, as a keyword index would see it.
    for share in (50, 10, 2):
        for it in items:
            it.payload[f"in_{share}"] = it.payload["bucket"] < share
    for it in items:
        it.payload["in_0.5"] = it.payload["bucket"] == 0 and int(it.id[1:]) % 2 == 0
    payload_index = PayloadIndex()
    for it in items:
        payload_index.add(it)

    rng = random.Random(seed + 1)
    qs = [rng.choice(items).vector for _ in range(queries)]
    rows = []
    for label in ("50", "10", "2", "0.5"):
        cond = {f"in_{label}": True}
        matches = PayloadIndex.cardinality(payload_index.match_all(cond))
        totals: Dict[str, List[float]] = {}
        for q in qs:
            truth = exact.search(q, k, filter_predicate=lambda p, c=cond: all(p.get(f) == v for f, v in c.items()))
            for res in (
                post_filter_search(hnsw, q, k, cond, ef_search),
                in_graph_search(hnsw, payload_index, q, k, cond, ef_search),
                pre_filter_search(hnsw, payload_index, q, k, cond),
                planned_search(hnsw, payload_index, q, k, cond, ef_search),
            ):
                r = recall_at_k(res.hits, truth, k) if truth else 1.0
                acc = totals.setdefault(res.strategy, [0.0, 0.0])
                acc[0] += r
                acc[1] += res.distance_calls
        for strategy, (recall_sum, calls_sum) in totals.items():
            rows.append({
                "selectivity_pct": label,
                "matches": matches,
                "strategy": strategy,
                "recall": round(recall_sum / queries, 3),
                "distance_calls": round(calls_sum / queries),
            })
    return rows


def main() -> None:
    print(f"{'filter':>7} {'matches':>8} {'strategy':>22} {'recall@10':>10} {'dist calls':>11}")
    for row in selectivity_report():
        print(f"{row['selectivity_pct'] + '%':>7} {row['matches']:>8} {row['strategy']:>22} "
              f"{row['recall']:>10.3f} {row['distance_calls']:>11}")


if __name__ == "__main__":
    main()
