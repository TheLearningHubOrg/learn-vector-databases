"""
Multi-vector (late-interaction) retrieval, the ColBERT scoring model (Masterclass M3).

A document is a bag of token vectors instead of one pooled vector. Relevance is
MaxSim: for each query token take its best-matching document token, then sum.

    maxsim(Q, D) = sum over q in Q of max over d in D of <q, d>

`MultiVectorIndex.search` runs the usual two-stage plan: a cheap candidate
search on one mean-pooled vector per document, then exact MaxSim on the
shortlist. `search_exact` scores every document and is the ground truth.

Run:  python -m src.learn_vector_databases.multivector
"""

from __future__ import annotations

import heapq
import random
from typing import Dict, List, Sequence, Tuple

from .vectordb import dot, l2_normalize

Tokens = Sequence[Sequence[float]]


def maxsim(query_tokens: Tokens, doc_tokens: Tokens) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    return sum(max(dot(q, d) for d in doc_tokens) for q in query_tokens)


def mean_pool(tokens: Tokens) -> List[float]:
    dims = len(tokens[0])
    return l2_normalize([sum(t[i] for t in tokens) / len(tokens) for i in range(dims)])


class MultiVectorIndex:
    def __init__(self) -> None:
        self.docs: Dict[str, List[List[float]]] = {}
        self.pooled: Dict[str, List[float]] = {}

    def add(self, doc_id: str, tokens: Tokens) -> None:
        if not tokens:
            raise ValueError("a document needs at least one token vector")
        normalised = [l2_normalize(list(t)) for t in tokens]
        self.docs[doc_id] = normalised
        self.pooled[doc_id] = mean_pool(normalised)

    def search_exact(self, query_tokens: Tokens, k: int = 10) -> List[Tuple[str, float]]:
        q = [l2_normalize(list(t)) for t in query_tokens]
        return heapq.nlargest(k, ((d, maxsim(q, toks)) for d, toks in self.docs.items()), key=lambda x: x[1])

    def search(self, query_tokens: Tokens, k: int = 10, candidates: int = 50) -> List[Tuple[str, float]]:
        q = [l2_normalize(list(t)) for t in query_tokens]
        pooled_q = mean_pool(q)
        shortlist = heapq.nlargest(candidates, self.pooled, key=lambda d: dot(pooled_q, self.pooled[d]))
        return heapq.nlargest(k, ((d, maxsim(q, self.docs[d])) for d in shortlist), key=lambda x: x[1])

    def search_token_candidates(self, query_tokens: Tokens, k: int = 10, per_token: int = 20) -> List[Tuple[str, float]]:
        """Candidate generation at token level: each query token pulls the documents that own its
        nearest document tokens (ColBERT-style). Costs a scan over all token vectors here; real
        engines put those tokens in an ANN index or compress them (PLAID centroids)."""
        q = [l2_normalize(list(t)) for t in query_tokens]
        candidates = set()
        for qt in q:
            nearest = heapq.nlargest(per_token, ((dot(qt, t), d) for d, toks in self.docs.items() for t in toks))
            candidates.update(d for _, d in nearest)
        return heapq.nlargest(k, ((d, maxsim(q, self.docs[d])) for d in candidates), key=lambda x: x[1])

    def storage_floats(self) -> Dict[str, int]:
        token_floats = sum(len(t) * len(t[0]) for t in self.docs.values())
        pooled_floats = sum(len(v) for v in self.pooled.values())
        return {"token_vectors": token_floats, "pooled_vectors": pooled_floats}


def synthetic_corpus(docs: int = 300, dims: int = 32, topics: int = 40, seed: int = 3):
    """Each document mixes 2-4 topics with 3-8 noisy tokens per topic: a stand-in for passages
    that cover several subjects, which is where one pooled vector loses information."""
    rng = random.Random(seed)
    centers = [l2_normalize([rng.gauss(0, 1) for _ in range(dims)]) for _ in range(topics)]

    def token(c: List[float]) -> List[float]:
        return l2_normalize([x + rng.gauss(0, 0.3) for x in c])

    corpus = {}
    for i in range(docs):
        chosen = rng.sample(range(topics), rng.randint(2, 4))
        corpus[f"d{i}"] = [token(centers[t]) for t in chosen for _ in range(rng.randint(3, 8))]
    queries = []
    for _ in range(20):
        chosen = rng.sample(range(topics), 2)
        queries.append([token(centers[t]) for t in chosen for _ in range(2)])
    return corpus, queries


def main() -> None:
    corpus, queries = synthetic_corpus()
    index = MultiVectorIndex()
    for doc_id, tokens in corpus.items():
        index.add(doc_id, tokens)
    for candidates in (10, 30, 100):
        recalls = []
        for q in queries:
            truth = {d for d, _ in index.search_exact(q, 10)}
            got = {d for d, _ in index.search(q, 10, candidates)}
            recalls.append(len(truth & got) / 10)
        print(f"pooled shortlist {candidates:>3} -> MaxSim recall@10 = {sum(recalls) / len(recalls):.3f}")
    for per_token in (10, 30):
        recalls = []
        for q in queries:
            truth = {d for d, _ in index.search_exact(q, 10)}
            got = {d for d, _ in index.search_token_candidates(q, 10, per_token)}
            recalls.append(len(truth & got) / 10)
        print(f"token candidates {per_token:>3} per query token -> recall@10 = {sum(recalls) / len(recalls):.3f}")
    print("storage (floats):", index.storage_floats())


if __name__ == "__main__":
    main()
