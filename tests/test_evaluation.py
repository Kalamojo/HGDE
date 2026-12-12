from types import SimpleNamespace
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import numpy as np

from src.utils.eval import ContrastiveEval, TripletEval
from src.utils.predictions import Predictions


def make_feedback_case(true_labels, predicted_labels, test_items=None):
    embeddings = np.arange(len(true_labels) * 2, dtype=np.float32).reshape(-1, 2)
    benchmark = SimpleNamespace(
        embeddings=embeddings,
        items=None,
        true_labels=np.asarray(true_labels),
        test_items=set(test_items or ()),
    )
    predictions = Predictions()
    predictions.update_labels(np.asarray(predicted_labels, dtype=np.int_))
    predictions.update_embeddings(embeddings)
    return benchmark, predictions

'''
    tests to see if the contrastive eval actually returns incorectly clusters examples
'''
def test_contrastive_eval_samples_only_valid_non_test_corrections():
    benchmark, predictions = make_feedback_case(
        [0, 0, 1, 1, 0], [0, 1, 1, 1, 0], test_items={4}
    )
    evaluator = ContrastiveEval(
        batch_size=1, normalize_embeddings=False, seed=3
    )
    evaluator.setup_data(benchmark)

    evaluator.update(predictions, benchmark)

    first, second, should_be_closer = evaluator.dataset.pairs[0]
    if should_be_closer:
        assert benchmark.true_labels[first] == benchmark.true_labels[second]
        assert predictions.labels[first] != predictions.labels[second]
    else:
        assert benchmark.true_labels[first] != benchmark.true_labels[second]
        assert predictions.labels[first] == predictions.labels[second]
    assert 4 not in (first, second)
    assert evaluator.loader is not None

'''
    tests to make sure that the anchor has the same class as the positive example and different from negative
'''
def test_triplet_eval_samples_same_class_positives_and_different_class_negatives():
    benchmark, predictions = make_feedback_case(
        [0, 0, 1, 1, 0, 1],
        [0, 1, 1, 1, 0, 0],
    )
    evaluator = TripletEval(
        batch_size=2, normalize_embeddings=False, triplets_per_round=2, seed=4
    )
    evaluator.setup_data(benchmark)

    evaluator.update(predictions, benchmark)

    assert evaluator.dataset.triplets
    for anchor, positive, negative in evaluator.dataset.triplets:
        assert benchmark.true_labels[anchor] == benchmark.true_labels[positive]
        assert benchmark.true_labels[anchor] != benchmark.true_labels[negative]
    assert evaluator.loader is not None

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))