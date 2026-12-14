from types import SimpleNamespace
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import numpy as np
import torch

from src.utils.clusterings import Clusterer, HDBSCANClusterer, KMeansClusterer
from src.utils.data.datasets import ContrastiveDataset, TripletDataset
from src.utils.graphs import build_knn_graph
from src.utils.models.neural_nets import JayNet, JohnNet, SparseAutoencoder

'''
    tests to see if the contrastive dataset will normalize embeddings and create feedback pairs
'''
def test_contrastive_dataset_normalizes_and_returns_feedback_tensors():
    benchmark = SimpleNamespace(
        items=None,
        embeddings=np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32),
    )
    dataset = ContrastiveDataset(benchmark, normalize_embeddings=True)
    dataset.append_data((0, 1, True))
    dataset.update_stuff(benchmark.embeddings, np.array([0, 1]))

    item = dataset[0]

    assert torch.allclose(dataset.embeddings[0], torch.tensor([0.6, 0.8]))
    assert torch.equal(dataset.embeddings[1], torch.zeros(2))
    assert item["ind1"].item() == 0
    assert item["ind2"].item() == 1
    assert item["closer"].item()
    assert dataset.unconstrained.shape == (2, 2)

'''
    tests to see that the triplet dataset creates triplets and normalizes embeddings
'''
def test_triplet_dataset_appends_examples_and_normalizes_embeddings():
    benchmark = SimpleNamespace(
        items=None,
        embeddings=np.array([[3.0, 4.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float32),
    )
    dataset = TripletDataset(benchmark, normalize_embeddings=True)
    dataset.append_data([(0, 1, 2)])

    item = dataset[0]

    assert len(dataset) == 1
    assert torch.allclose(dataset.embeddings[0], torch.tensor([0.6, 0.8]))
    assert [item[key].item() for key in ("anchor_ind", "positive_ind", "negative_ind")] == [0, 1, 2]
'''
Tests that union keeps one-way neighbor choices and mutual keeps reciprocal choices.
'''
@pytest.mark.parametrize("symmetrize, expected_edges", [
    ("union", [(0, 1), (1, 0), (1, 2), (2, 1)]),
    ("mutual", [(0, 1), (1, 0)]),
])
def test_build_knn_graph_symmetrizes_neighbor_choices(symmetrize, expected_edges):
    embeddings = np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]])
    graph = build_knn_graph(embeddings, k=1, symmetrize=symmetrize)

    assert graph.num_nodes == 3
    assert sorted(map(tuple, graph.edge_index.T)) == expected_edges


'''
    tests to see that the output shapes are the expected shapes (same as input)
'''
def test_neural_networks_preserve_batch_shape_and_normalize_outputs():
    torch.manual_seed(0)
    embeddings = torch.randn(4, 3)

    for model in (JohnNet(3, hidden_size=5, dropout=0), JayNet(3, hidden_size=5)):
        output = model(embeddings)
        assert output.shape == embeddings.shape
        assert torch.allclose(torch.linalg.vector_norm(output, dim=1), torch.ones(4), atol=1e-5)

    encoded, adaption, decoded = SparseAutoencoder(3, hidden_size=6, key_features_size=2)(embeddings)
    assert encoded.shape == (4, 6)
    assert adaption.shape == embeddings.shape
    assert decoded.shape == embeddings.shape

'''
    tests to see if the clusterers work as expected and assign labels to all examples
'''
def test_clusterer_wrappers_return_labels_for_all_samples(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "2")
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]])
    kmeans_labels = KMeansClusterer(2, random_state=0).run(embeddings)
    hdbscan_labels = HDBSCANClusterer(min_clusters_size=2).run(embeddings)

    assert kmeans_labels.shape == (4,)
    assert kmeans_labels[0] == kmeans_labels[1]
    assert kmeans_labels[2] == kmeans_labels[3]
    assert hdbscan_labels.shape == (4,)

'''
    tests to see if the clusterer will accept any type of well defined label assignment because we want to work with any clusterer
'''
def test_clusterer_wraps_an_existing_fit_predict_method():
    class FixedMethod:
        def fit_predict(self, embeddings):
            return [1] * len(embeddings)

    labels = Clusterer(FixedMethod()).run(np.zeros((3, 2)))

    assert labels.dtype == np.int_
    assert labels.tolist() == [1, 1, 1]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
