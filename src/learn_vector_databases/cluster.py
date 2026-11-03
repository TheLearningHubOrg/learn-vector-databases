"""
Distribution primitives (Stage 6): shard routing, scatter-gather and replica quorums.

- stable_hash / shard_for: deterministic routing. Python's built-in hash() is
  salted per process, so it must never decide where data lives.
- ConsistentHashRing: virtual nodes, so adding a node moves about 1/N of the keys.
- ShardedCollection: one HNSW index per shard; queries scatter to every shard
  (or only to the shard that owns a shard key) and gather a global top-k.
- ReplicatedValue: N replicas with versioned writes, to show why R + W > N
  gives read-your-writes and R + W <= N can return stale data.

Run:  python -m src.learn_vector_databases.cluster
"""

from __future__ import annotations

import bisect
import hashlib
import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .vectordb import DistanceMetric, HNSWIndex, SearchResult, VectorItem


def stable_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")


def shard_for(key: str, shard_count: int) -> int:
    """Modulo routing: simple, but changing shard_count moves almost every key."""
    return stable_hash(key) % shard_count


class ConsistentHashRing:
    def __init__(self, nodes: Sequence[str] = (), vnodes: int = 64) -> None:
        self.vnodes = vnodes
        self._ring: List[Tuple[int, str]] = []
        for node in nodes:
            self.add_node(node)

    def add_node(self, node: str) -> None:
        for v in range(self.vnodes):
            bisect.insort(self._ring, (stable_hash(f"{node}#{v}"), node))

    def remove_node(self, node: str) -> None:
        self._ring = [entry for entry in self._ring if entry[1] != node]

    def node_for(self, key: str) -> str:
        if not self._ring:
            raise LookupError("ring is empty")
        i = bisect.bisect(self._ring, (stable_hash(key), "￿")) % len(self._ring)
        return self._ring[i][1]


def moved_fraction(keys: Sequence[str], before: Dict[str, str], after: Dict[str, str]) -> float:
    return sum(before[k] != after[k] for k in keys) / len(keys)


class ShardedCollection:
    """Hash-partitioned collection. With `shard_key`, a payload field decides placement
    (custom sharding / partition keys) and queries that name it touch one shard."""

    def __init__(self, shards: int, dimensions: int, metric: DistanceMetric = DistanceMetric.COSINE,
                 shard_key: Optional[str] = None, **hnsw: Any) -> None:
        self.shard_key = shard_key
        self.shards = [HNSWIndex(dimensions=dimensions, metric=metric, seed=i, **hnsw) for i in range(shards)]

    def _route(self, item: VectorItem) -> int:
        key = str(item.payload[self.shard_key]) if self.shard_key else item.id
        return shard_for(key, len(self.shards))

    def insert(self, item: VectorItem) -> int:
        shard = self._route(item)
        self.shards[shard].add(item)
        return shard

    def search(self, query: Sequence[float], k: int = 10, ef_search: int = 40,
               shard_key_value: Optional[str] = None) -> Tuple[SearchResult, int]:
        """Return (global top-k, shards touched)."""
        if shard_key_value is not None:
            if self.shard_key is None:
                raise ValueError("collection has no shard key")
            targets = [self.shards[shard_for(str(shard_key_value), len(self.shards))]]
            wanted = shard_key_value

            def accept(payload: Dict[str, Any]) -> bool:
                return str(payload.get(self.shard_key)) == str(wanted)
        else:
            targets, accept = self.shards, None
        # Each shard returns its own top-k; the global top-k is a k-way merge of those lists.
        partials = [s.search(query, k=k, ef_search=ef_search, filter_predicate=accept) for s in targets]
        merged = heapq.nsmallest(k, (hit for part in partials for hit in part), key=lambda h: h[1])
        return merged, len(targets)


@dataclass
class Replica:
    version: int = 0
    value: Any = None
    online: bool = True


@dataclass
class ReplicatedValue:
    """Toy model of a replicated record with write and read quorums."""

    n: int = 3
    replicas: List[Replica] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.replicas:
            self.replicas = [Replica() for _ in range(self.n)]

    def write(self, value: Any, w: int) -> bool:
        """Apply to the first w online replicas; succeed only if w acknowledged."""
        version = max(r.version for r in self.replicas) + 1
        acked = 0
        for r in self.replicas:
            if r.online and acked < w:
                r.version, r.value = version, value
                acked += 1
        return acked >= w

    def read(self, r: int, start: int = 0) -> Any:
        """Ask r replicas starting at `start` (a different set than the writer used) and keep the newest."""
        asked = [self.replicas[(start + i) % self.n] for i in range(self.n)]
        answers = [rep for rep in asked if rep.online][:r]
        if len(answers) < r:
            raise TimeoutError("not enough replicas online for this read quorum")
        return max(answers, key=lambda rep: rep.version).value


def overlapping(n: int, w: int, r: int) -> bool:
    """True when every read quorum intersects every write quorum."""
    return r + w > n


def main() -> None:
    keys = [f"doc-{i}" for i in range(10_000)]
    before = {k: f"node{shard_for(k, 4)}" for k in keys}
    after = {k: f"node{shard_for(k, 5)}" for k in keys}
    print(f"modulo 4 -> 5 shards moves {moved_fraction(keys, before, after):.0%} of keys")
    ring = ConsistentHashRing([f"node{i}" for i in range(4)])
    before = {k: ring.node_for(k) for k in keys}
    ring.add_node("node4")
    after = {k: ring.node_for(k) for k in keys}
    print(f"consistent hashing 4 -> 5 nodes moves {moved_fraction(keys, before, after):.0%} of keys")

    value = ReplicatedValue(n=3)
    value.write("v1", w=3)
    value.write("v2", w=1)
    print("N=3 W=1 R=1 read from another replica:", value.read(r=1, start=2), "(stale)")
    print("N=3 W=1 R=3 read:", value.read(r=3, start=2))


if __name__ == "__main__":
    main()
