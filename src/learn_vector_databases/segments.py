"""
A segmented write path (Stage 6.2 and 6.9), the shape Qdrant, Milvus and Lucene share.

    upsert/delete -> WAL (append, optional fsync) -> growing segment (flat, searchable at once)
    growing segment full -> seal -> build HNSW -> immutable sealed segment
    update or delete of a sealed point -> tombstone (the graph is not edited)
    compaction -> rebuild segments whose tombstone ratio is high, dropping dead points

A search fans out over the growing segment and every sealed segment and merges
the results, skipping tombstoned ids. `SegmentedCollection.recover` replays the
WAL, which is how a crashed node rebuilds the state it had not yet flushed.

Run:  python -m src.learn_vector_databases.segments
"""

from __future__ import annotations

import heapq
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from .vectordb import DistanceMetric, ExactKNNIndex, HNSWIndex, Predicate, SearchResult, VectorItem


@dataclass
class SealedSegment:
    index: HNSWIndex
    deleted: Set[str] = field(default_factory=set)

    @property
    def live(self) -> int:
        return len(self.index) - len(self.deleted)

    @property
    def dead_ratio(self) -> float:
        return len(self.deleted) / len(self.index) if len(self.index) else 0.0


class SegmentedCollection:
    def __init__(self, dimensions: int, metric: DistanceMetric = DistanceMetric.COSINE,
                 seal_threshold: int = 256, wal_path: Optional[str] = None, fsync: bool = False,
                 m: int = 16, ef_construction: int = 64) -> None:
        self.dimensions = dimensions
        self.metric = metric
        self.seal_threshold = seal_threshold
        self.wal_path = wal_path
        self.fsync = fsync
        self.m = m
        self.ef_construction = ef_construction
        self.growing = ExactKNNIndex(metric=metric)
        self.sealed: List[SealedSegment] = []
        self.location: Dict[str, Optional[int]] = {}   # id -> sealed segment number, None = growing
        self.seq = 0

    # ---- write path -------------------------------------------------------------------

    def _log(self, record: Dict[str, Any]) -> None:
        self.seq += 1
        if self.wal_path is None:
            return
        with open(self.wal_path, "a", encoding="utf-8") as wal:
            wal.write(json.dumps({"seq": self.seq, **record}) + "\n")
            if self.fsync:
                wal.flush()
                os.fsync(wal.fileno())   # durability point: without it a power cut can lose the tail

    def _forget(self, point_id: str) -> None:
        where = self.location.pop(point_id, "absent")
        if where is None:
            del self.growing.items[point_id]
        elif where != "absent":
            self.sealed[where].deleted.add(point_id)      # tombstone, the graph is untouched

    def upsert(self, item: VectorItem, log: bool = True) -> None:
        if len(item.vector) != self.dimensions:
            raise ValueError(f"expected {self.dimensions} dimensions, got {len(item.vector)}")
        if log:
            self._log({"op": "upsert", "id": item.id, "vector": item.vector, "payload": item.payload})
        self._forget(item.id)
        self.growing.add(item)
        self.location[item.id] = None
        if len(self.growing) >= self.seal_threshold:
            self.seal()

    def delete(self, point_id: str, log: bool = True) -> bool:
        if point_id not in self.location:
            return False
        if log:
            self._log({"op": "delete", "id": point_id})
        self._forget(point_id)
        return True

    def _build(self, items: Sequence[VectorItem]) -> HNSWIndex:
        index = HNSWIndex(dimensions=self.dimensions, metric=self.metric, M=self.m,
                          ef_construction=self.ef_construction, seed=len(self.sealed))
        for item in items:
            index.add(item)
        return index

    def seal(self) -> None:
        """Freeze the growing segment and index it. Real engines do this on a background thread."""
        if not len(self.growing):
            return
        number = len(self.sealed)
        self.sealed.append(SealedSegment(self._build(list(self.growing.items.values()))))
        for point_id in self.growing.items:
            self.location[point_id] = number
        self.growing = ExactKNNIndex(metric=self.metric)

    def compact(self, min_dead_ratio: float = 0.2) -> int:
        """Merge every segment above the tombstone threshold into one fresh segment. Returns segments removed."""
        victims = [i for i, seg in enumerate(self.sealed) if seg.dead_ratio >= min_dead_ratio]
        if not victims:
            return 0
        survivors = [item for i in victims for pid, item in self.sealed[i].index.items.items()
                     if pid not in self.sealed[i].deleted]
        keep = [seg for i, seg in enumerate(self.sealed) if i not in victims]
        if survivors:
            keep.append(SealedSegment(self._build(survivors)))
        self.sealed = keep
        self.location = {pid: None for pid in self.growing.items}
        for number, seg in enumerate(self.sealed):
            for pid in seg.index.items:
                if pid not in seg.deleted:
                    self.location[pid] = number
        return len(victims) - (1 if survivors else 0)

    # ---- read path --------------------------------------------------------------------

    def search(self, query: Sequence[float], k: int = 10, ef_search: int = 40,
               filter_predicate: Optional[Predicate] = None) -> SearchResult:
        partials: List[SearchResult] = [self.growing.search(query, k, filter_predicate)]
        for seg in self.sealed:
            if seg.live == 0:
                continue
            index = seg.index

            def accept(pid: str, dead: Set[str] = seg.deleted, items: Dict[str, VectorItem] = index.items) -> bool:
                return pid not in dead and (filter_predicate is None or filter_predicate(items[pid].payload))

            entry = index._greedy_descend(query, index.enter_point, index.max_level, 1)
            found = index._search_layer(query, [entry], max(k, ef_search), 0, accept=accept)
            partials.append([(index.items[pid], d) for d, pid in found[:k]])
        return heapq.nsmallest(k, (hit for part in partials for hit in part), key=lambda h: h[1])

    def get(self, point_id: str) -> Optional[VectorItem]:
        where = self.location.get(point_id, "absent")
        if where == "absent":
            return None
        if where is None:
            return self.growing.items[point_id]
        return self.sealed[where].index.items[point_id]

    def __len__(self) -> int:
        return len(self.location)

    def stats(self) -> Dict[str, Any]:
        return {
            "points": len(self),
            "growing": len(self.growing),
            "sealed_segments": len(self.sealed),
            "tombstones": sum(len(s.deleted) for s in self.sealed),
            "wal_seq": self.seq,
        }

    # ---- recovery ---------------------------------------------------------------------

    @classmethod
    def recover(cls, wal_path: str, dimensions: int, **kwargs: Any) -> "SegmentedCollection":
        """Rebuild state by replaying the WAL in order. A torn last line (crash mid-write) is ignored."""
        collection = cls(dimensions, wal_path=None, **kwargs)
        with open(wal_path, encoding="utf-8") as wal:
            for line in wal:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if record["op"] == "upsert":
                    collection.upsert(VectorItem(record["id"], record["vector"], record["payload"]), log=False)
                else:
                    collection.delete(record["id"], log=False)
                collection.seq = record["seq"]
        collection.wal_path = wal_path
        return collection


def main() -> None:
    import random
    import tempfile

    from .vectordb import l2_normalize

    rng = random.Random(5)
    with tempfile.TemporaryDirectory() as tmp:
        wal = os.path.join(tmp, "wal.jsonl")
        col = SegmentedCollection(dimensions=16, seal_threshold=100, wal_path=wal)
        for i in range(450):
            col.upsert(VectorItem(f"p{i}", l2_normalize([rng.gauss(0, 1) for _ in range(16)])))
        print("after 450 upserts:      ", col.stats())
        for i in range(0, 200, 2):
            col.delete(f"p{i}")
        print("after 100 deletes:      ", col.stats())
        print("segments removed by compaction:", col.compact(min_dead_ratio=0.3))
        print("after compaction:       ", col.stats())
        restored = SegmentedCollection.recover(wal, dimensions=16, seal_threshold=100)
        print("recovered from the WAL: ", restored.stats())


if __name__ == "__main__":
    main()
