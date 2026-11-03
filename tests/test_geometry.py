"""Tests for the Stage 1-3 exercise helpers in geometry.py."""

import math
import random

import pytest

from src.learn_vector_databases.geometry import RandomHyperplaneLSH, distance_contrast, estimate_memory
from src.learn_vector_databases.vectordb import l2_normalize


def test_distance_contrast_shrinks_with_dimension():
    low, mid, high = (distance_contrast(d) for d in (2, 32, 512))
    assert low > mid > high
    assert high < 0.5  # near and far neighbours are almost equally far


def test_lsh_signature_is_deterministic_and_sized():
    lsh = RandomHyperplaneLSH(dimensions=8, bits=12, seed=3)
    v = [0.1 * i for i in range(8)]
    assert lsh.signature(v) == lsh.signature(v)
    assert lsh.signature(v) < 2**12


def test_lsh_puts_near_duplicates_in_the_same_bucket_more_often():
    rng = random.Random(1)
    lsh = RandomHyperplaneLSH(dimensions=32, bits=8, seed=5)
    same_near = same_far = 0
    for _ in range(200):
        base = l2_normalize([rng.gauss(0, 1) for _ in range(32)])
        near = l2_normalize([x + rng.gauss(0, 0.05) for x in base])
        far = l2_normalize([rng.gauss(0, 1) for _ in range(32)])
        same_near += lsh.signature(base) == lsh.signature(near)
        same_far += lsh.signature(base) == lsh.signature(far)
    assert same_near > 5 * max(1, same_far)


def test_lsh_candidates_and_collision_probability():
    lsh = RandomHyperplaneLSH(dimensions=2, bits=4)
    lsh.add("a", [1.0, 0.0])
    assert "a" in lsh.candidates([1.0, 0.01])
    assert RandomHyperplaneLSH.collision_probability(0.0) == 1.0
    assert RandomHyperplaneLSH.collision_probability(math.pi / 2) == pytest.approx(0.5)


def test_estimate_memory_matches_the_readme_formula():
    est = estimate_memory(1_000_000, 1536, m=16)
    assert est.vectors_bytes == 1_000_000 * 1536 * 4
    assert est.graph_bytes == 1_000_000 * 32 * 4
    assert 5.8 < est.total_gib < 5.9
    assert estimate_memory(1000, 1536, dtype="binary").vectors_bytes == 1000 * 192
    with pytest.raises(ValueError):
        estimate_memory(1, 1, dtype="int4")


def test_recall_sweep_is_monotonic_enough():
    from src.learn_vector_databases.sweep import run_sweep

    res = run_sweep(points=200, dims=8, queries=10, ef_values=(10, 80), nprobe_values=(1, 14))
    (_, low_ef, _), (_, high_ef, _) = res["hnsw"]
    (_, one_probe, _), (_, all_probes, _) = res["ivf"]
    assert high_ef >= low_ef
    assert all_probes == 1.0  # nprobe = nlist scans every list: exact
    assert one_probe <= all_probes


def test_quantization_report_orders_methods_sensibly():
    from src.learn_vector_databases.sweep import quantization_report

    r = quantization_report(points=300, dims=16, queries=10, pq_m=4, pq_ks=16)
    assert r["sq8"] >= r["bq_only"]
    assert r["pq_rescore_x4"] >= r["pq_adc"]
    assert r["bq_rescore_x16"] >= r["bq_only"]
