"""
Zero-downtime embedding migration (Masterclass M5).

Changing the embedding model changes every vector, and vectors from two
models cannot be compared. The safe sequence is:

    1. create collection v2 next to v1, the alias still points at v1
    2. dual-write: new and changed documents go to both collections
    3. backfill v2 from the source of truth in checkpointed batches
    4. shadow-read: run real queries against both and compare the top-k
    5. flip the alias atomically; keep v1 for a rollback window, then drop it

AliasRegistry, DualWriter, Backfill and shadow_compare are the pieces.

Run:  python -m src.learn_vector_databases.migration
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple


class Upsertable(Protocol):
    def upsert(self, item, log: bool = True) -> None: ...


class AliasRegistry:
    """alias -> collection name. A swap is one assignment under a lock, so a reader sees old or new, never neither."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._aliases: Dict[str, str] = {}
        self.history: List[Tuple[str, Optional[str], str]] = []

    def resolve(self, alias: str) -> str:
        with self._lock:
            return self._aliases[alias]

    def point(self, alias: str, collection: str) -> Optional[str]:
        with self._lock:
            previous = self._aliases.get(alias)
            self._aliases[alias] = collection
            self.history.append((alias, previous, collection))
            return previous

    def rollback(self, alias: str) -> str:
        with self._lock:
            for name, previous, current in reversed(self.history):
                if name == alias and previous is not None and current == self._aliases[alias]:
                    self._aliases[alias] = previous
                    self.history.append((alias, current, previous))
                    return previous
        raise LookupError(f"no earlier target for alias {alias!r}")


@dataclass
class DualWriter:
    """Writes every change to the live collection and, while a migration runs, to the new one.
    Each side embeds with its own model, so the writer takes one embed function per target."""

    old: Upsertable
    old_embed: Callable[[str], List[float]]
    new: Optional[Upsertable] = None
    new_embed: Optional[Callable[[str], List[float]]] = None
    failures: List[str] = field(default_factory=list)

    def write(self, doc_id: str, text: str, payload: Dict, make_item: Callable) -> None:
        self.old.upsert(make_item(doc_id, self.old_embed(text), payload))
        if self.new is not None and self.new_embed is not None:
            try:
                self.new.upsert(make_item(doc_id, self.new_embed(text), payload))
            except Exception:              # the live path must not fail because v2 did
                self.failures.append(doc_id)  # replay these before the cut-over


@dataclass
class Backfill:
    """Copies the source of truth into the new collection in batches, recording a checkpoint after each."""

    batch_size: int = 100
    checkpoint: int = 0

    def run(self, docs: Sequence[Tuple[str, str, Dict]], target: Upsertable, embed: Callable[[str], List[float]],
            make_item: Callable, max_batches: Optional[int] = None) -> int:
        batches = 0
        while self.checkpoint < len(docs):
            if max_batches is not None and batches >= max_batches:
                break
            for doc_id, text, payload in docs[self.checkpoint:self.checkpoint + self.batch_size]:
                target.upsert(make_item(doc_id, embed(text), payload))   # upserts are idempotent, so a re-run is safe
            self.checkpoint = min(len(docs), self.checkpoint + self.batch_size)
            batches += 1
        return self.checkpoint


def overlap_at_k(a: Sequence[str], b: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(a[:k]) & set(b[:k])) / k


def shadow_compare(queries: Iterable[str], old_search: Callable[[str], List[str]], new_search: Callable[[str], List[str]],
                   k: int = 10, worst: int = 3) -> Dict[str, object]:
    """Mean top-k overlap between the two collections, plus the queries that disagree most.

    Overlap is a change detector, not a quality score: a better model can legitimately
    disagree. Review the worst queries by hand or with judged relevance labels."""
    scored = [(overlap_at_k(old_search(q), new_search(q), k), q) for q in queries]
    scored.sort()
    mean = sum(s for s, _ in scored) / len(scored) if scored else 1.0
    return {"mean_overlap": round(mean, 3), "worst": scored[:worst]}


def main() -> None:
    from .hybrid import tokenize

    aliases = AliasRegistry()
    aliases.point("docs", "docs_v1")
    docs = [(f"d{i}", f"document number {i} about topic {i % 7}", {}) for i in range(1000)]
    store: Dict[str, Dict[str, List[float]]] = {"docs_v1": {}, "docs_v2": {}}

    class Target:
        def __init__(self, name: str) -> None:
            self.name = name

        def upsert(self, item, log: bool = True) -> None:
            store[self.name][item[0]] = item[1]

    def make_item(doc_id, vec, payload):
        return (doc_id, vec)

    def embed_v2(text):
        return [float(len(t)) for t in tokenize(text)]

    backfill = Backfill(batch_size=250)
    backfill.run(docs, Target("docs_v2"), embed_v2, make_item, max_batches=2)
    print("checkpoint after 2 batches:", backfill.checkpoint)
    backfill.run(docs, Target("docs_v2"), embed_v2, make_item)      # resumes from the checkpoint
    print("checkpoint after resume:   ", backfill.checkpoint, "points in v2:", len(store["docs_v2"]))
    aliases.point("docs", "docs_v2")
    print("alias now ->", aliases.resolve("docs"), "| rollback ->", aliases.rollback("docs"))


if __name__ == "__main__":
    main()
