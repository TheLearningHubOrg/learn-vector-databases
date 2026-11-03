"""
Hybrid search building blocks (Stage 5 and Masterclass M2).

- BM25Index: an inverted index with Okapi BM25 scoring, the lexical half of hybrid search.
- rrf: Reciprocal Rank Fusion, which uses ranks only.
- relative_score_fusion: min-max normalise each list, then a weighted sum (alpha).
- dbsf: Distribution-Based Score Fusion, normalising by mean +/- 3 standard deviations.

Every fusion function takes ranked lists of (doc_id, score) with higher = better
and returns one fused list in the same shape. Convert distances first, for
example `score = 1 - cosine_distance`.

Run:  python -m src.learn_vector_databases.hybrid
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

Ranked = List[Tuple[str, float]]

# Keeps hyphenated identifiers such as "cve-2024-38077" or "gpt-4o" as one token.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 over an in-memory inverted index.

    score(q, d) = sum over terms t in q of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, Dict[str, int]] = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_len: Dict[str, int] = {}

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.doc_len:
            raise ValueError(f"duplicate doc {doc_id!r}")
        terms = tokenize(text)
        self.doc_len[doc_id] = len(terms)
        for term, tf in Counter(terms).items():
            self.postings[term][doc_id] = tf

    def idf(self, term: str) -> float:
        n_docs = len(self.doc_len)
        df = len(self.postings.get(term, {}))
        return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> Ranked:
        if not self.doc_len:
            return []
        avgdl = sum(self.doc_len.values()) / len(self.doc_len)
        scores: Dict[str, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():   # only documents that contain the term are touched
                norm = 1 - self.b + self.b * self.doc_len[doc_id] / avgdl
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def rrf(rankings: Sequence[Ranked], k: int = 60, limit: int = 10) -> Ranked:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    fused: Dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _score) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def _min_max(ranking: Ranked) -> Dict[str, float]:
    if not ranking:
        return {}
    scores = [s for _, s in ranking]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return {d: 1.0 for d, _ in ranking}
    return {d: (s - lo) / (hi - lo) for d, s in ranking}


def relative_score_fusion(dense: Ranked, sparse: Ranked, alpha: float = 0.5, limit: int = 10) -> Ranked:
    """alpha * norm(dense) + (1 - alpha) * norm(sparse). alpha=1 is pure vector, 0 is pure keyword."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    nd, ns = _min_max(dense), _min_max(sparse)
    fused = {d: alpha * nd.get(d, 0.0) + (1 - alpha) * ns.get(d, 0.0) for d in set(nd) | set(ns)}
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def dbsf(rankings: Sequence[Ranked], limit: int = 10) -> Ranked:
    """Distribution-Based Score Fusion: map mean-3sd..mean+3sd to 0..1 per list, clip, then sum."""
    fused: Dict[str, float] = defaultdict(float)
    for ranking in rankings:
        if not ranking:
            continue
        scores = [s for _, s in ranking]
        mean = sum(scores) / len(scores)
        sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
        lo, hi = mean - 3 * sd, mean + 3 * sd
        for doc_id, s in ranking:
            fused[doc_id] += 0.5 if hi == lo else min(1.0, max(0.0, (s - lo) / (hi - lo)))
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def main() -> None:
    corpus = {
        "kb1": "Patch for CVE-2024-38077 remote desktop licensing buffer overflow",
        "kb2": "How to harden remote desktop gateways against memory corruption attacks",
        "kb3": "Rotating TLS certificates on the load balancer without downtime",
        "kb4": "Remote desktop licensing service: install and activate",
        "kb5": "Heap overflow mitigations in Windows services explained",
    }
    bm25 = BM25Index()
    for doc_id, text in corpus.items():
        bm25.add(doc_id, text)
    sparse = bm25.search("CVE-2024-38077 overflow", k=5)
    # Dense scores as an embedding model might produce them: kb2 and kb5 are "about" the topic.
    dense = [("kb2", 0.83), ("kb5", 0.80), ("kb1", 0.78), ("kb4", 0.61), ("kb3", 0.22)]
    print("BM25:      ", [(d, round(s, 3)) for d, s in sparse])
    print("dense:     ", dense)
    print("RRF:       ", [(d, round(s, 4)) for d, s in rrf([dense, sparse])])
    print("RSF a=0.5: ", [(d, round(s, 3)) for d, s in relative_score_fusion(dense, sparse, 0.5)])
    print("DBSF:      ", [(d, round(s, 3)) for d, s in dbsf([dense, sparse])])


if __name__ == "__main__":
    main()
