"""
Recall vs latency sweep for the starter HNSW and IVF indexes (Stage 2 exercise).

Run:  python -m src.learn_vector_databases.sweep --points 1000 --dims 32
      python -m src.learn_vector_databases.sweep --quantization --points 2000 --dims 64

Data is clustered (20 Gaussian blobs on the unit sphere), which is closer to
real embeddings than uniform noise. Exact kNN provides the ground truth.
"""

from __future__ import annotations

import argparse
import heapq
import random
import time
from typing import Dict, List, Sequence, Tuple

from .vectordb import (
    BinaryQuantizer,
    DistanceMetric,
    ExactKNNIndex,
    HNSWIndex,
    IVFIndex,
    ProductQuantizer,
    ScalarQuantizer,
    VectorItem,
    binary_search_with_rescore,
    calculate_distance,
    l2_normalize,
    recall_at_k,
)


def make_clustered(count: int, dims: int, clusters: int = 20, spread: float = 0.35, seed: int = 42) -> List[List[float]]:
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(dims)] for _ in range(clusters)]
    out = []
    for _ in range(count):
        c = rng.choice(centers)
        out.append(l2_normalize([x + rng.gauss(0.0, spread) for x in c]))
    return out


def _measure(search, queries: Sequence[List[float]], truth, k: int) -> Tuple[float, float]:
    start = time.perf_counter()
    recalls = [recall_at_k(search(q), t, k) for q, t in zip(queries, truth)]
    per_query_ms = (time.perf_counter() - start) / len(queries) * 1000
    return sum(recalls) / len(recalls), per_query_ms


def run_sweep(points: int = 1000, dims: int = 32, queries: int = 30, k: int = 10, m: int = 16,
              ef_values: Sequence[int] = (10, 20, 40, 80), nprobe_values: Sequence[int] = (1, 2, 4, 8)) -> Dict[str, list]:
    data = make_clustered(points + queries, dims)
    items = [VectorItem(f"v{i}", v) for i, v in enumerate(data[:points])]
    qs = data[points:]

    exact = ExactKNNIndex(DistanceMetric.COSINE)
    exact.add_batch(items)
    truth = [exact.search(q, k) for q in qs]

    hnsw = HNSWIndex(dims, DistanceMetric.COSINE, M=m, ef_construction=64)
    for it in items:
        hnsw.add(it)
    ivf = IVFIndex(nlist=max(1, int(points ** 0.5)), metric=DistanceMetric.COSINE)
    ivf.train_and_build(items, iterations=10)

    result: Dict[str, list] = {"hnsw": [], "ivf": []}
    for ef in ef_values:
        r, ms = _measure(lambda q, ef=ef: hnsw.search(q, k, ef_search=ef), qs, truth, k)
        result["hnsw"].append((ef, r, ms))
    for p in nprobe_values:
        r, ms = _measure(lambda q, p=p: ivf.search(q, k, nprobe=p), qs, truth, k)
        result["ivf"].append((p, r, ms))
    return result


def quantization_report(points: int = 2000, dims: int = 64, queries: int = 50, k: int = 10,
                        pq_m: int = 16, pq_ks: int = 32) -> Dict[str, float]:
    """Recall@k of SQ8, PQ (ADC) and BQ against exact cosine search, with and without rescoring."""
    data = make_clustered(points + queries, dims)
    items = [VectorItem(f"v{i}", v) for i, v in enumerate(data[:points])]
    qs = data[points:]
    exact = ExactKNNIndex(DistanceMetric.COSINE)
    exact.add_batch(items)
    truth = [exact.search(q, k) for q in qs]

    def mean_recall(search) -> float:
        return round(sum(recall_at_k(search(q), t, k) for q, t in zip(qs, truth)) / len(qs), 3)

    def top(scored):
        return heapq.nsmallest(k, scored, key=lambda pair: pair[1])

    report: Dict[str, float] = {}

    sq = ScalarQuantizer(quantile=0.99)
    sq.fit([it.vector for it in items])
    approx = {it.id: sq.dequantize(sq.quantize(it.vector)) for it in items}
    report["sq8"] = mean_recall(lambda q: top((it, calculate_distance(q, approx[it.id], DistanceMetric.COSINE)) for it in items))

    pq = ProductQuantizer(dims, m=pq_m, ks=pq_ks)
    pq.fit([it.vector for it in items], iterations=8)
    codes = {it.id: pq.encode(it.vector) for it in items}

    def pq_search(q, rescore: int = 0):
        table = pq.distance_table(q)
        if not rescore:
            return top((it, pq.adc_distance(table, codes[it.id])) for it in items)
        shortlist = heapq.nsmallest(k * rescore, items, key=lambda it: pq.adc_distance(table, codes[it.id]))
        return top((it, calculate_distance(q, it.vector, DistanceMetric.COSINE)) for it in shortlist)

    report["pq_adc"] = mean_recall(pq_search)
    report["pq_rescore_x4"] = mean_recall(lambda q: pq_search(q, rescore=4))

    bq = BinaryQuantizer(dims)
    bits = {it.id: bq.quantize_to_bits(it.vector) for it in items}

    def bq_only(q):
        qb = bq.quantize_to_bits(q)
        return top((it, bq.hamming_distance(qb, bits[it.id])) for it in items)

    report["bq_only"] = mean_recall(bq_only)
    for factor in (4, 8, 16):
        report[f"bq_rescore_x{factor}"] = mean_recall(
            lambda q, f=factor: binary_search_with_rescore(items, q, k, oversampling=f))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--dims", type=int, default=32)
    parser.add_argument("--quantization", action="store_true", help="report SQ8 / PQ / BQ recall instead")
    args = parser.parse_args()
    if args.quantization:
        for name, recall in quantization_report(points=args.points, dims=args.dims).items():
            print(f"{name:16} recall@10={recall:.3f}")
        return
    res = run_sweep(points=args.points, dims=args.dims)
    for ef, r, ms in res["hnsw"]:
        print(f"HNSW ef_search={ef:<4} recall@10={r:.3f}  {ms:6.2f} ms/query")
    for p, r, ms in res["ivf"]:
        print(f"IVF  nprobe={p:<4}    recall@10={r:.3f}  {ms:6.2f} ms/query")


if __name__ == "__main__":
    main()
