import numpy as np
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.metrics import (
    all_metrics,
    compute_metrics,
    pair_auc,
    pairwise_precision_recall,
    sample_pairs,
)

'''
    tests to make sure the metrics are perfect when the labels are perfect
'''
def test_perfect_clustering_has_perfect_class_and_pairwise_metrics():
    labels = np.array(["cat", "cat", "dog", "dog"])
    clusters = np.array([1, 1, 0, 0])

    metrics = compute_metrics(clusters, labels)
    precision, recall, f1 = pairwise_precision_recall(clusters, labels)

    assert metrics["ari"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)

'''
    tests that the pairwise metrics are calculated correctly
'''
def test_pairwise_metrics_report_mixed_cluster_precision_and_recall():
    labels = np.array([0, 0, 1, 1])
    clusters = np.zeros(4, dtype=np.int_)

    precision, recall, f1 = pairwise_precision_recall(clusters, labels)

    assert precision == 1 / 3
    assert recall == 1.0
    assert np.isclose(f1, 0.5)

'''
    tests to see if sampling pairs creates distinct pairs
'''
def test_sample_pairs_returns_distinct_indices_and_handles_small_inputs():
    pairs = sample_pairs(np.array([2, 4, 8]), 100, np.random.default_rng(7))
    empty_pairs = sample_pairs(np.array([2]), 5, np.random.default_rng(7))

    assert pairs.shape == (100, 2)
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert set(np.unique(pairs)).issubset({2, 4, 8})
    assert empty_pairs.shape == (0, 2)

'''
    tests to see if auc is calculated correctly
'''
def test_pair_auc_ranks_same_class_items_closer():
    embeddings = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    pairs = np.array([[0, 1], [2, 3], [0, 2], [1, 3]])

    assert pair_auc(embeddings, labels, pairs) == 1.0
    assert np.isnan(pair_auc(embeddings, labels, np.array([[0, 1], [2, 3]])))
    assert np.isnan(pair_auc(embeddings, labels, np.empty((0, 2), dtype=int)))

'''
    tests to see if the test metrics are saved as well
'''
def test_all_metrics_populates_test_metrics_and_pair_auc():
    embeddings = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    pairs = np.array([[0, 1], [0, 2], [2, 3], [1, 3]])

    metrics = all_metrics(
        embeddings, labels, labels,
        test_mask=np.array([True, True, True, True]),
        auc_pairs=pairs,
    )

    assert metrics["ari"] == 1.0
    assert metrics["test_ari"] == 1.0
    assert metrics["test_pair_auc"] == 1.0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))