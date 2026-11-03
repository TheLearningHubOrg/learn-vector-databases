"""
Matryoshka-style truncation and funnel search (Masterclass M4).

Models trained with Matryoshka Representation Learning put the most useful
information in the first dimensions, so a prefix of the vector (renormalised)
is itself a usable embedding. A funnel search ranks everything with a short
prefix, keeps a shortlist, and rescores it with the full vector.

`matryoshka_like` fakes that property with variance that decays across
dimensions. It is a stand-in for a real MRL model, good enough to show the
mechanics and the recall/cost trade-off.

Run:  python -m src.learn_vector_databases.matryoshka
"""

from __future__ import annotations

import heapq
import random
from typing import Dict, List, Sequence, Tuple

from .vectordb import dot, l2_normalize


def truncate(vector: Sequence[float], dims: int) -> List[float]:
    """Keep the first `dims` values and renormalise. Skipping the renormalise breaks cosine scores."""
    if not 0 < dims <= len(vector):
        raise ValueError(f"dims must be in 1..{len(vector)}")
    return l2_normalize(list(vector[:dims]))


def matryoshka_like(count: int, dims: int = 128, clusters: int = 30, seed: int = 9) -> List[List[float]]:
    rng = random.Random(seed)
    scale = [1.0 / (1 + i / 8) for i in range(dims)]       # early dimensions carry more signal
    centers = [[rng.gauss(0, 1) * s for s in scale] for _ in range(clusters)]
    return [l2_normalize([c[i] + rng.gauss(0, 0.6) * scale[i] for i in range(dims)])
            for c in (rng.choice(centers) for _ in range(count))]


def exact_top(vectors: Sequence[Sequence[float]], query: Sequence[float], k: int) -> List[int]:
    return heapq.nlargest(k, range(len(vectors)), key=lambda i: dot(query, vectors[i]))


def funnel_search(full: Sequence[Sequence[float]], short: Sequence[Sequence[float]], query: Sequence[float],
                  k: int, shortlist: int) -> Tuple[List[int], int]:
    """Rank with the prefix vectors, rescore `shortlist` candidates at full size.
    Returns (ids, multiply-adds spent) so the cost can be compared with a full scan."""
    short_dims = len(short[0])
    q_short = truncate(query, short_dims)
    candidates = heapq.nlargest(shortlist, range(len(short)), key=lambda i: dot(q_short, short[i]))
    ids = heapq.nlargest(k, candidates, key=lambda i: dot(query, full[i]))
    cost = len(short) * short_dims + shortlist * len(full[0])
    return ids, cost


def report(points: int = 3000, dims: int = 128, queries: int = 30, k: int = 10) -> List[Dict[str, float]]:
    data = matryoshka_like(points + queries, dims)
    corpus, qs = data[:points], data[points:]
    rows = []
    for short_dims in (8, 16, 32):
        short = [truncate(v, short_dims) for v in corpus]
        for shortlist in (0, 30, 100):
            recalls, cost = [], 0
            for q in qs:
                truth = set(exact_top(corpus, q, k))
                if shortlist == 0:
                    got = set(exact_top(short, truncate(q, short_dims), k))
                    cost = points * short_dims
                else:
                    ids, cost = funnel_search(corpus, short, q, k, shortlist)
                    got = set(ids)
                recalls.append(len(truth & got) / k)
            rows.append({"prefix_dims": short_dims, "shortlist": shortlist,
                         "recall": round(sum(recalls) / len(recalls), 3),
                         "cost_vs_full": round(cost / (points * dims), 3)})
    return rows


def main() -> None:
    print(f"{'prefix':>6} {'rescore':>8} {'recall@10':>10} {'cost vs full scan':>18}")
    for row in report():
        label = "none" if row["shortlist"] == 0 else str(row["shortlist"])
        print(f"{row['prefix_dims']:>6} {label:>8} {row['recall']:>10.3f} {row['cost_vs_full']:>18.3f}")


if __name__ == "__main__":
    main()
