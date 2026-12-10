from types import SimpleNamespace

import numpy as np
import torch
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.adapters import NNAdapter, PairwiseClassifierAdapter, SupervisedClassifierAdapter
from src.utils.data.datasets import ContrastiveDataset, TripletDataset
from src.utils.eval import ContrastiveEval, TripletEval
from src.utils.predictions import Predictions


class FixedClusterer:
    def run(self, embeddings):
        if len(embeddings) != 4:
            raise ValueError("This test clusterer expects four embeddings")
        return np.array([0, 0, 1, 1], dtype=np.int_)


@pytest.mark.parametrize("evaluator_type", [ContrastiveEval, TripletEval])
def test_correct_predictions_do_not_create_an_empty_data_loader(evaluator_type):
    embeddings = np.array([[0.0], [1.0]], dtype=np.float32)
    benchmark = SimpleNamespace(
        embeddings=embeddings,
        items=None,
        true_labels=np.array([0, 1]),
        test_items=set(),
    )
    predictions = Predictions()
    predictions.update_labels(np.array([0, 1]))
    predictions.update_embeddings(embeddings)
    evaluator = evaluator_type(batch_size=2, seed=0)
    evaluator.setup_data(benchmark)

    evaluator.update(predictions, benchmark)

    assert len(evaluator.dataset) == 0
    assert evaluator.loader is None
    model = torch.nn.Linear(1, 1)
    adapter = NNAdapter(
        FixedClusterer(), epochs=1, model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01), verbose=False
    )
    assert adapter.learn(evaluator) == []


def test_supervised_classifier_trains_only_on_non_test_labels():
    benchmark = SimpleNamespace(
        embeddings=np.array([[-2.0], [-1.0], [1.0], [2.0], [10.0]]),
        true_labels=np.array(["left", "left", "right", "right", "held-out"]),
        unique_labels=np.array(["left", "right", "held-out"]),
        test_mask=np.array([False, False, False, False, True]),
    )
    torch.manual_seed(0)
    adapter = SupervisedClassifierAdapter(epochs=2, hidden_size=8, verbose=False)

    adapter.setup_predictions(benchmark)

    assert adapter.predictions.labels.shape == (5,)
    assert adapter.predictions.labels.dtype == np.int_


def test_pairwise_classifier_learns_from_contrastive_feedback():
    embeddings = np.array([[0.0], [0.1], [4.0], [4.1]], dtype=np.float32)
    benchmark = SimpleNamespace(
        embeddings=embeddings,
        unique_labels=np.array(["first", "second"]),
        items=None,
    )
    dataset = ContrastiveDataset(benchmark, normalize_embeddings=False)
    dataset.pairs = [(0, 1, True), (2, 3, True), (0, 2, False), (1, 3, False)]
    torch.manual_seed(0)
    adapter = PairwiseClassifierAdapter(
        FixedClusterer(), epochs=100, learning_rate=0.01, hidden_size=8, verbose=False
    )
    adapter.setup_predictions(benchmark)

    losses = adapter.learn(SimpleNamespace(dataset=dataset))
    labels = adapter.predict(benchmark)

    assert len(losses) == 100
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert adapter.predictions.embeddings is benchmark.embeddings


def test_pairwise_classifier_learns_from_triplet_feedback():
    embeddings = np.array([[0.0], [0.1], [4.0], [4.1]], dtype=np.float32)
    benchmark = SimpleNamespace(
        embeddings=embeddings,
        unique_labels=np.array(["first", "second"]),
        items=None,
    )
    dataset = TripletDataset(benchmark, normalize_embeddings=False)
    dataset.triplets = [(0, 1, 2), (3, 2, 0)]
    torch.manual_seed(0)
    adapter = PairwiseClassifierAdapter(
        FixedClusterer(), epochs=100, learning_rate=0.01, hidden_size=8, verbose=False
    )
    adapter.setup_predictions(benchmark)

    losses = adapter.learn(SimpleNamespace(dataset=dataset))
    labels = adapter.predict(benchmark)

    assert len(losses) == 100
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]

if __name__ == "__main__":
    test_correct_predictions_do_not_create_an_empty_data_loader(ContrastiveEval)
    test_correct_predictions_do_not_create_an_empty_data_loader(TripletEval)
    test_supervised_classifier_trains_only_on_non_test_labels()
    test_pairwise_classifier_learns_from_contrastive_feedback()
    test_pairwise_classifier_learns_from_triplet_feedback()
    print("All classification adapter tests passed.")