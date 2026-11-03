"""Tests for the Stage 1-3 code that the README walks through."""

import random

import pytest

from src.learn_vector_databases.vectordb import (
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
    sparse_dot,
)


def random_items(n, dim, seed=1, categories=10):
    rng = random.Random(seed)
    return [
        VectorItem(
            f"p{i}",
            l2_normalize([rng.gauss(0, 1) for _ in range(dim)]),
            {"category": i % categories},
        )
        for i in range(n)
    ]


# ---- Stage 1 ---------------------------------------------------------------


def test_squared_euclidean_ranks_like_euclidean():
    q = [0.2, 0.4, 0.1]
    pts = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.3, 0.3]]
    by_l2 = sorted(pts, key=lambda p: calculate_distance(q, p, DistanceMetric.EUCLIDEAN))
    by_sq = sorted(pts, key=lambda p: calculate_distance(q, p, DistanceMetric.SQUARED_EUCLIDEAN))
    assert by_l2 == by_sq


def test_normalised_vectors_l2_squared_equals_twice_cosine_distance():
    rng = random.Random(3)
    for _ in range(20):
        u = l2_normalize([rng.gauss(0, 1) for _ in range(16)])
        v = l2_normalize([rng.gauss(0, 1) for _ in range(16)])
        l2sq = calculate_distance(u, v, DistanceMetric.SQUARED_EUCLIDEAN)
        cos = calculate_distance(u, v, DistanceMetric.COSINE)
        assert l2sq == pytest.approx(2 * cos, abs=1e-9)


def test_sparse_dot_only_touches_shared_dimensions():
    a = {3: 0.5, 17: 1.0, 9001: 2.0}
    b = {17: 0.25, 9001: 0.5, 42: 9.0}
    assert sparse_dot(a, b) == pytest.approx(1.0 * 0.25 + 2.0 * 0.5)


# ---- Stage 2 ---------------------------------------------------------------


def test_recall_at_k():
    a, b, c = VectorItem("a", [0.0]), VectorItem("b", [1.0]), VectorItem("c", [2.0])
    assert recall_at_k([(a, 0), (c, 0)], [(a, 0), (b, 0)], k=2) == 0.5


def test_ivf_with_all_probes_matches_exact_search():
    items = random_items(300, 8)
    exact = ExactKNNIndex(DistanceMetric.EUCLIDEAN)
    exact.add_batch(items)
    ivf = IVFIndex(nlist=10, nprobe=1, metric=DistanceMetric.EUCLIDEAN, seed=4)
    ivf.train_and_build(items, iterations=5)
    q = items[7].vector
    truth = exact.search(q, k=10)
    assert recall_at_k(ivf.search(q, k=10, nprobe=10), truth, 10) == 1.0
    assert len(ivf.search(q, k=10, nprobe=1)) <= 10


def test_hnsw_recall_is_high_on_random_data():
    items = random_items(600, 16)
    exact = ExactKNNIndex(DistanceMetric.EUCLIDEAN)
    exact.add_batch(items)
    hnsw = HNSWIndex(16, DistanceMetric.EUCLIDEAN, M=8, ef_construction=64, ef_search=64)
    for it in items:
        hnsw.add(it)
    rng = random.Random(9)
    queries = [l2_normalize([rng.gauss(0, 1) for _ in range(16)]) for _ in range(25)]
    recalls = [recall_at_k(hnsw.search(q, k=10), exact.search(q, k=10), 10) for q in queries]
    assert sum(recalls) / len(recalls) >= 0.9


def test_hnsw_degree_never_exceeds_limits():
    hnsw = HNSWIndex(8, M=4, ef_construction=32)
    for it in random_items(200, 8):
        hnsw.add(it)
    for level, layer in hnsw.graph.items():
        limit = hnsw.M0 if level == 0 else hnsw.M
        assert all(len(links) <= limit for links in layer.values())


def test_filtered_hnsw_fills_k_even_with_a_selective_filter():
    items = random_items(500, 8, categories=50)  # each category is 2% of the data
    hnsw = HNSWIndex(8, M=8, ef_construction=48, ef_search=16)
    for it in items:
        hnsw.add(it)
    hits = hnsw.search(items[0].vector, k=5, filter_predicate=lambda p: p["category"] == 3)
    assert len(hits) == 5
    assert all(item.payload["category"] == 3 for item, _ in hits)


def test_hnsw_rejects_duplicate_ids():
    hnsw = HNSWIndex(2)
    hnsw.add(VectorItem("a", [0.0, 1.0]))
    with pytest.raises(ValueError):
        hnsw.add(VectorItem("a", [1.0, 0.0]))


# ---- Stage 3 ---------------------------------------------------------------


def test_scalar_quantizer_clips_outliers_with_quantile():
    rng = random.Random(5)
    data = [[rng.uniform(-1, 1)] for _ in range(999)] + [[50.0]]
    naive, clipped = ScalarQuantizer(), ScalarQuantizer(quantile=0.99)
    naive.fit(data)
    clipped.fit(data)
    x = [0.3]
    err_naive = abs(naive.dequantize(naive.quantize(x))[0] - 0.3)
    err_clipped = abs(clipped.dequantize(clipped.quantize(x))[0] - 0.3)
    assert err_clipped < err_naive
    assert clipped.quantize([50.0]) == [255]  # outliers saturate instead of stretching the range


def test_product_quantizer_round_trip_and_adc():
    items = random_items(400, 8, seed=11)
    vectors = [it.vector for it in items]
    pq = ProductQuantizer(dimensions=8, m=4, ks=16, seed=2)
    pq.fit(vectors, iterations=8)
    codes = [pq.encode(v) for v in vectors]
    assert all(len(c) == 4 for c in codes)  # 4 bytes instead of 32

    q = vectors[0]
    table = pq.distance_table(q)
    # ADC equals the exact distance between the query and the decoded vector.
    exact_to_decoded = calculate_distance(q, pq.decode(codes[5]), DistanceMetric.SQUARED_EUCLIDEAN)
    assert ProductQuantizer.adc_distance(table, codes[5]) == pytest.approx(exact_to_decoded)

    ranked = sorted(range(len(codes)), key=lambda i: ProductQuantizer.adc_distance(table, codes[i]))
    assert 0 in ranked[:10]  # the query's own code lands near the top


def test_product_quantizer_validates_shape():
    with pytest.raises(ValueError):
        ProductQuantizer(dimensions=10, m=3)


def test_binary_rescore_beats_hamming_only():
    items = random_items(800, 64, seed=21)
    exact = ExactKNNIndex(DistanceMetric.COSINE)
    exact.add_batch(items)
    q = l2_normalize([random.Random(8).gauss(0, 1) for _ in range(64)])
    truth = exact.search(q, k=10)
    no_rescore = binary_search_with_rescore(items, q, k=10, oversampling=1.0)
    rescored = binary_search_with_rescore(items, q, k=10, oversampling=8.0)
    assert recall_at_k(rescored, truth, 10) >= recall_at_k(no_rescore, truth, 10)
    assert recall_at_k(rescored, truth, 10) >= 0.7
