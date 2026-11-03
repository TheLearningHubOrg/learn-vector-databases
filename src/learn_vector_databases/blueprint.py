"""
Flagship blueprint in miniature (Masterclass M6): a multi-tenant hybrid retrieval service.

It wires the guide's pieces together the way the Qdrant service in M6 does:

- SegmentedCollection (WAL, growing + sealed HNSW segments, tombstones) for dense vectors
- one shared collection, tenant isolation by a mandatory tenant filter
- BM25Index per tenant for the lexical side
- RRF to fuse dense and lexical candidates (oversampled prefetch, then fuse)
- an AliasRegistry so a re-embedding migration can swap collections atomically

`embed` is injected. Tests and the demo use a deterministic hashing embedder,
production would call an embedding model.

Run:  python -m src.learn_vector_databases.blueprint
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Dict, List, Optional, Tuple

from .hybrid import BM25Index, rrf, tokenize
from .migration import AliasRegistry
from .segments import SegmentedCollection
from .vectordb import DistanceMetric, VectorItem, l2_normalize

Embed = Callable[[str], List[float]]


def hashing_embedder(dims: int = 64) -> Embed:
    """Feature hashing of tokens and character trigrams. Not semantic, but deterministic and
    good enough to give near-duplicate texts nearby vectors in tests."""

    def embed(text: str) -> List[float]:
        vec = [0.0] * dims
        for token in tokenize(text):
            padded = f"#{token}#"
            for gram in [token] + [padded[i:i + 3] for i in range(len(padded) - 2)]:
                h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
                vec[h % dims] += 1.0 if (h >> 32) & 1 else -1.0
        return l2_normalize(vec) if any(vec) else [1.0 / math.sqrt(dims)] * dims

    return embed


class KnowledgeService:
    def __init__(self, embed: Embed, dims: int, alias: str = "kb", seal_threshold: int = 200,
                 wal_path: Optional[str] = None) -> None:
        self.alias = alias
        self.embedders: Dict[str, Tuple[Embed, int]] = {}   # each version keeps its own model
        self.aliases = AliasRegistry()
        self.collections: Dict[str, SegmentedCollection] = {}
        self.lexical: Dict[str, Dict[str, BM25Index]] = {}
        self.texts: Dict[str, str] = {}
        self._create(f"{alias}_v1", embed, dims, seal_threshold, wal_path)
        self.aliases.point(alias, f"{alias}_v1")

    def _create(self, name: str, embed: Embed, dims: int, seal_threshold: int, wal_path: Optional[str]) -> None:
        self.embedders[name] = (embed, dims)
        self.collections[name] = SegmentedCollection(dims, DistanceMetric.COSINE, seal_threshold, wal_path)
        self.lexical[name] = {}

    def _live(self) -> str:
        return self.aliases.resolve(self.alias)

    def ingest(self, tenant_id: str, doc_id: str, text: str, **payload) -> None:
        self._ingest(self._live(), tenant_id, doc_id, text, payload)

    def _ingest(self, name: str, tenant_id: str, doc_id: str, text: str, payload: Dict) -> None:
        if not tenant_id:
            raise ValueError("tenant_id is mandatory")
        key = f"{tenant_id}:{doc_id}"                     # ids are tenant-scoped, so tenants cannot overwrite each other
        embed, _ = self.embedders[name]
        self.collections[name].upsert(VectorItem(key, embed(text), {"tenant_id": tenant_id, "doc_id": doc_id, **payload}))
        bm25 = self.lexical[name].setdefault(tenant_id, BM25Index())
        if key not in bm25.doc_len:
            bm25.add(key, text)
        self.texts[key] = text

    def search(self, tenant_id: str, query: str, k: int = 5, prefetch: int = 20, mode: str = "hybrid") -> List[Dict]:
        if not tenant_id:
            raise ValueError("tenant_id is mandatory")
        name = self._live()
        collection = self.collections[name]
        embed, _ = self.embedders[name]
        dense_hits = collection.search(embed(query), k=prefetch,
                                       filter_predicate=lambda p: p.get("tenant_id") == tenant_id)
        dense = [(item.id, 1.0 - dist) for item, dist in dense_hits]
        bm25 = self.lexical[name].get(tenant_id)
        sparse = bm25.search(query, prefetch) if bm25 else []
        sparse = [(d, s) for d, s in sparse if d in collection.location]   # skip deleted docs
        if mode == "dense":
            ranked = dense[:k]
        elif mode == "lexical":
            ranked = sparse[:k]
        else:
            ranked = rrf([dense, sparse], limit=k)
        return [{"doc_id": d.split(":", 1)[1], "score": round(s, 4), "text": self.texts[d]} for d, s in ranked]

    def delete(self, tenant_id: str, doc_id: str) -> bool:
        return self.collections[self._live()].delete(f"{tenant_id}:{doc_id}")

    def reembed(self, new_embed: Embed, new_dims: int, seal_threshold: int = 200) -> str:
        """Build the next version from the stored texts, then flip the alias. The old version stays for rollback.
        A production rebuild runs while traffic continues, with a DualWriter keeping both versions current."""
        old = self._live()
        new_name = f"{self.alias}_v{int(old.rsplit('_v', 1)[1]) + 1}"
        self._create(new_name, new_embed, new_dims, seal_threshold, None)
        source = self.collections[old]
        for key in list(source.location):
            item = source.get(key)
            extra = {f: v for f, v in item.payload.items() if f not in ("tenant_id", "doc_id")}
            self._ingest(new_name, item.payload["tenant_id"], item.payload["doc_id"], self.texts[key], extra)
        self.aliases.point(self.alias, new_name)
        return new_name


def main() -> None:
    svc = KnowledgeService(hashing_embedder(64), dims=64)
    for i, text in enumerate([
        "Reset a forgotten password from the sign-in page",
        "Rotate API keys every 90 days and revoke unused ones",
        "Error E1042 means the upload exceeded the 25 MB limit",
        "Enable single sign-on with SAML for your workspace",
    ]):
        svc.ingest("acme", f"a{i}", text)
    svc.ingest("globex", "g0", "Error E1042 in Globex means a billing hold")
    for mode in ("dense", "lexical", "hybrid"):
        print(f"{mode:>8}:", [h["doc_id"] for h in svc.search("acme", "what does error E1042 mean", k=3, mode=mode)])
    print("tenant isolation, globex sees only:", [h["doc_id"] for h in svc.search("globex", "E1042")])
    print("alias after re-embedding ->", svc.reembed(hashing_embedder(128), 128))
    print("hybrid after migration:", [h["doc_id"] for h in svc.search("acme", "E1042 upload limit", k=2)])


if __name__ == "__main__":
    main()
