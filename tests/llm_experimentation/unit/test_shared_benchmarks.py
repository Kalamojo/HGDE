"""Unit tests for src/utils/data/benchmarks.py's held-out test split (TestBenchmark): its size, that the same
seed gives the same split, and that build_clusters leaves test items out. Uses a toy benchmark, no database.

Run:  python -m pytest tests/llm_experimentation/unit/test_shared_benchmarks.py
"""

import numpy as np

from helpers import make_toy_benchmark

LABELS = np.array(["red", "blue", "green", "pink"] * 25, dtype=object)


def test_test_split_size():
    assert make_toy_benchmark(LABELS, 0.2).test_mask.sum() == 20 and make_toy_benchmark(LABELS, 0.0).test_mask.sum() == 0


def test_test_items_match_the_mask():
    b = make_toy_benchmark(LABELS, 0.2)
    assert b.test_items == set(np.flatnonzero(b.test_mask).tolist())


def test_same_seed_same_split():
    assert make_toy_benchmark(LABELS, seed=3).test_items == make_toy_benchmark(LABELS, seed=3).test_items
    assert make_toy_benchmark(LABELS, seed=3).test_items != make_toy_benchmark(LABELS, seed=4).test_items


def test_build_clusters_leaves_out_test_items():
    b = make_toy_benchmark(LABELS, 0.2)
    clusters = b.build_clusters(LABELS)
    assert set().union(*clusters.values()) == set(range(len(LABELS))) - b.test_items
