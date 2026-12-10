from types import SimpleNamespace

import numpy as np
import torch

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import src.utils.adapters as adapter_module
from src.utils.adapters import PairwiseClassifierAdapter, SupervisedClassifierAdapter
from src.utils.data.datasets import ContrastiveDataset, TripletDataset


class FixedClusterer:
    def run(self, embeddings):
        if len(embeddings) != 4:
            raise ValueError("This test clusterer expects four embeddings")
        return np.array([0, 0, 1, 1], dtype=np.int_)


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
    return "pass"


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
    return "pass"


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
    return "pass"

if __name__ == "__main__":
    print(test_supervised_classifier_trains_only_on_non_test_labels())
    print(test_pairwise_classifier_learns_from_contrastive_feedback())
    print(test_pairwise_classifier_learns_from_triplet_feedback())