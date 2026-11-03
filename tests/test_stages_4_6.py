"""Tests for the Stage 5 and Stage 6 code the README walks through."""

import os
import random

import pytest

from src.learn_vector_databases.cluster import (
    ConsistentHashRing,
    ReplicatedValue,
    ShardedCollection,
    moved_fraction,
    overlapping,
    shard_for,
    stable_hash,
)
from src.learn_vector_databases.filtering import (
    CountingHNSW,
    PayloadIndex,
    build_dataset,
    in_graph_search,
    planned_search,
    post_filter_search,
    pre_filter_search,
)
from src.learn_vector_databases.hybrid import BM25Index, dbsf, relative_score_fusion, rrf, tokenize
from src.learn_vector_databases.segments import SegmentedCollection
from src.learn_vector_databases.vectordb import DistanceMetric, ExactKNNIndex, VectorItem, l2_normalize, recall_at_k


def unit(rng, dims):
    return l2_normalize([rng.gauss(0, 1) for _ in range(dims)])


# ---- Stage 5: filtering ------------------------------------------------------------------


@pytest.fixture(scope="module")
def filtered_setup():
    items = build_dataset(points=400, dims=16, seed=4)
    for it in items:
        it.payload["rare"] = it.payload["bucket"] < 3          # about 3% of rows
        it.payload["common"] = it.payload["bucket"] < 60       # about 60% of rows
    hnsw = CountingHNSW(dimensions=16, metric=DistanceMetric.COSINE, M=12, ef_construction=48, seed=4)
    exact = ExactKNNIndex(metric=DistanceMetric.COSINE)
    payload_index = PayloadIndex()
    for it in items:
        hnsw.add(it)
        exact.add(it)
        payload_index.add(it)
    return items, hnsw, exact, payload_index


def test_payload_index_bitmaps_and_cardinality():
    idx = PayloadIndex()
    for i in range(10):
        idx.add(VectorItem(f"x{i}", [0.0], {"tenant": "a" if i < 4 else "b", "even": i % 2 == 0}))
    both = idx.match_all({"tenant": "a", "even": True})
    assert PayloadIndex.cardinality(both) == 2
    assert sorted(idx.iter_ids(both)) == ["x0", "x2"]
    assert PayloadIndex.cardinality(idx.any_of("tenant", ["a", "b"])) == 10
    assert idx.contains(both, "x2") and not idx.contains(both, "x1")
    with pytest.raises(ValueError):
        idx.add(VectorItem("x0", [0.0]))


def test_post_filter_loses_recall_on_a_selective_filter(filtered_setup):
    items, hnsw, exact, payload_index = filtered_setup
    cond = {"rare": True}
    q = items[7].vector
    truth = exact.search(q, 10, filter_predicate=lambda p: p["rare"])
    post = post_filter_search(hnsw, q, 10, cond, ef_search=40)
    pre = pre_filter_search(hnsw, payload_index, q, 10, cond)
    assert len(post.hits) < len(truth)
    assert recall_at_k(pre.hits, truth, 10) == 1.0
    assert pre.distance_calls == PayloadIndex.cardinality(payload_index.match_all(cond))


def test_in_graph_filter_returns_only_matching_rows_with_full_recall(filtered_setup):
    items, hnsw, exact, payload_index = filtered_setup
    q = items[11].vector
    res = in_graph_search(hnsw, payload_index, q, 10, {"common": True}, ef_search=40)
    truth = exact.search(q, 10, filter_predicate=lambda p: p["common"])
    assert all(it.payload["common"] for it, _ in res.hits)
    assert recall_at_k(res.hits, truth, 10) >= 0.9
    assert res.distance_calls < len(items)            # a permissive filter does not degrade to a scan


def test_planner_switches_strategy_on_cardinality(filtered_setup):
    items, hnsw, _, payload_index = filtered_setup
    q = items[3].vector
    assert planned_search(hnsw, payload_index, q, 5, {"rare": True}, brute_force_below=50).strategy == "planned->pre-filter"
    assert planned_search(hnsw, payload_index, q, 5, {"common": True}, brute_force_below=50).strategy == "planned->in-graph"


# ---- Stage 5: hybrid ---------------------------------------------------------------------


def test_tokenizer_keeps_identifiers_whole():
    assert tokenize("Patch CVE-2024-38077 now, v1.2.3!") == ["patch", "cve-2024-38077", "now", "v1.2.3"]


def test_bm25_prefers_rare_terms_and_shorter_documents():
    bm25 = BM25Index()
    bm25.add("a", "error code E1042 upload failed")
    bm25.add("b", "upload guide upload tips upload limits and many other upload words here")
    bm25.add("c", "billing overview")
    top = bm25.search("E1042 upload", k=3)
    assert top[0][0] == "a"
    assert {d for d, _ in top} == {"a", "b"}
    assert bm25.idf("e1042") > bm25.idf("upload")
    assert bm25.search("nothing matches") == []


def test_rrf_uses_ranks_not_scores():
    dense = [("x", 0.99), ("y", 0.98)]
    sparse = [("y", 1000.0), ("z", 1.0)]
    fused = rrf([dense, sparse], k=60)
    assert fused[0][0] == "y"                         # ranked high in both lists
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_relative_score_fusion_alpha_extremes():
    dense = [("x", 0.9), ("y", 0.1)]
    sparse = [("y", 9.0), ("x", 1.0)]
    assert relative_score_fusion(dense, sparse, alpha=1.0)[0][0] == "x"
    assert relative_score_fusion(dense, sparse, alpha=0.0)[0][0] == "y"
    with pytest.raises(ValueError):
        relative_score_fusion(dense, sparse, alpha=1.5)


def test_dbsf_scores_are_bounded_per_list():
    fused = dict(dbsf([[("a", 10.0), ("b", 5.0), ("c", 0.0)], [("a", 0.3), ("c", 0.2)]]))
    assert fused["a"] > fused["b"]
    assert all(0.0 <= v <= 2.0 for v in fused.values())


# ---- Stage 6: distribution ---------------------------------------------------------------


def test_stable_hash_is_deterministic_and_spread():
    assert stable_hash("tenant-42") == stable_hash("tenant-42")
    counts = [0] * 4
    for i in range(4000):
        counts[shard_for(f"k{i}", 4)] += 1
    assert min(counts) > 850


def test_consistent_hashing_moves_far_fewer_keys_than_modulo():
    keys = [f"k{i}" for i in range(3000)]
    mod_moved = moved_fraction(keys, {k: shard_for(k, 4) for k in keys}, {k: shard_for(k, 5) for k in keys})
    ring = ConsistentHashRing(["n0", "n1", "n2", "n3"])
    before = {k: ring.node_for(k) for k in keys}
    ring.add_node("n4")
    ring_moved = moved_fraction(keys, before, {k: ring.node_for(k) for k in keys})
    assert mod_moved > 0.7
    assert ring_moved < 0.35
    assert all(ring.node_for(k) == "n4" for k in keys if before[k] != ring.node_for(k))


def test_scatter_gather_matches_exact_and_shard_key_touches_one_shard():
    rng = random.Random(8)
    col = ShardedCollection(shards=3, dimensions=8, shard_key="tenant", M=8, ef_construction=32)
    exact = ExactKNNIndex(metric=DistanceMetric.COSINE)
    for i in range(150):
        it = VectorItem(f"p{i}", unit(rng, 8), {"tenant": f"t{i % 6}"})
        col.insert(it)
        exact.add(it)
    q = unit(rng, 8)
    hits, touched = col.search(q, k=5, ef_search=64)
    assert touched == 3
    assert recall_at_k(hits, exact.search(q, 5), 5) >= 0.8
    hits, touched = col.search(q, k=5, shard_key_value="t2")
    assert touched == 1
    assert all(h.payload["tenant"] == "t2" for h, _ in hits)


def test_quorum_overlap_prevents_stale_reads():
    assert overlapping(3, 2, 2) and not overlapping(3, 1, 1)
    value = ReplicatedValue(n=3)
    value.write("v1", w=3)
    assert value.write("v2", w=1)
    assert value.read(r=1, start=2) == "v1"           # R + W = 2 <= N: stale
    assert value.read(r=3, start=2) == "v2"
    value.replicas[1].online = value.replicas[2].online = False
    with pytest.raises(TimeoutError):
        value.read(r=2)


# ---- Stage 6: segmented write path -------------------------------------------------------


def test_segments_seal_tombstone_and_compact():
    rng = random.Random(2)
    col = SegmentedCollection(dimensions=8, seal_threshold=50, m=8, ef_construction=32)
    vectors = {f"p{i}": unit(rng, 8) for i in range(130)}
    for pid, vec in vectors.items():
        col.upsert(VectorItem(pid, vec))
    assert col.stats()["sealed_segments"] == 2 and col.stats()["growing"] == 30

    hits = col.search(vectors["p5"], k=1)             # sealed point is found
    assert hits[0][0].id == "p5"
    col.delete("p5")
    assert all(it.id != "p5" for it, _ in col.search(vectors["p5"], k=5))

    moved = unit(rng, 8)
    col.upsert(VectorItem("p6", moved))                # update of a sealed point = tombstone + new version
    assert col.search(moved, k=1)[0][0].id == "p6"
    assert col.get("p6").vector == moved

    for i in range(10, 40):
        col.delete(f"p{i}")
    assert col.compact(min_dead_ratio=0.3) == 0       # one victim rebuilt into one segment
    assert col.stats()["tombstones"] == 0
    assert len(col) == 130 - 1 - 30


def test_segments_recover_from_wal_with_torn_tail(tmp_path):
    wal = os.path.join(tmp_path, "wal.jsonl")
    rng = random.Random(3)
    col = SegmentedCollection(dimensions=4, seal_threshold=10, wal_path=wal, fsync=True, m=4, ef_construction=16)
    for i in range(25):
        col.upsert(VectorItem(f"p{i}", unit(rng, 4), {"n": i}))
    col.delete("p3")
    with open(wal, "a", encoding="utf-8") as f:
        f.write('{"seq": 99, "op": "ups')               # crash in the middle of a write
    restored = SegmentedCollection.recover(wal, dimensions=4, seal_threshold=10, m=4, ef_construction=16)
    assert len(restored) == 24
    assert restored.get("p3") is None
    assert restored.get("p20").payload == {"n": 20}
    assert restored.seq == 26
