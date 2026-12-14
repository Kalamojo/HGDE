from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.adapters import (
    GNNAdapter,
    JayAdapter,
    JohnAdapter,
    ProjectionAdapter,
    SAEAdapter,
)
from src.utils.eval import TripletEval
from src.utils.graphs import build_knn_graph

class FixedClusterer:
    def run(self, embeddings):
        if len(embeddings) != 4:
            raise ValueError("This test clusterer expects four embeddings")
        return np.array([0, 0, 1, 1], dtype=np.int_)


def make_embedding_benchmark():
    return SimpleNamespace(
        embeddings=np.array([
            [0.0, 1.0, 0.0],
            [0.1, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.1, 0.0, 1.0],
        ], dtype=np.float32),
        unique_labels=np.array(["a", "b"]),
    )

'''
    tests the basic setup of the adapters and their predictions
'''
@pytest.mark.parametrize("adapter_type", [JohnAdapter, JayAdapter, ProjectionAdapter, SAEAdapter, GNNAdapter])
def test_neural_embedding_adapters_setup_and_predict(adapter_type):
    benchmark = make_embedding_benchmark()
    clusterer = FixedClusterer()
    if adapter_type is SAEAdapter:
        adapter = adapter_type(
            clusterer, 1, 1e-3, benchmark.embeddings,
            hidden_size=6, key_features_size=2, verbose=False,
        )
        expected_dimensions = 2
    elif adapter_type is JayAdapter:
        adapter = adapter_type(
            clusterer, 1, 1e-3, benchmark.embeddings, hidden_size=6, verbose=False
        )
        expected_dimensions = 3
    elif adapter_type is GNNAdapter:
        graph = build_knn_graph(benchmark.embeddings, k=2)
        adapter = adapter_type(
            clusterer, 1, 1e-3, benchmark.embeddings, graph.edge_index,
            hidden_size=6, verbose=False,
        )
        expected_dimensions = 3
    else:
        adapter = adapter_type(
            clusterer, 1, 1e-3, benchmark.embeddings,
            hidden_size=6, dropout=0, verbose=False,
        )
        expected_dimensions = 3

    adapter.setup_predictions(benchmark)
    labels = adapter.predict(benchmark)

    assert labels.shape == (4,)
    assert adapter.predictions.labels is labels
    assert adapter.predictions.embeddings.shape == (4, expected_dimensions)


@pytest.fixture
def gnn_case():
    benchmark = make_embedding_benchmark()
    benchmark.items = None
    graph = build_knn_graph(benchmark.embeddings, k=2)
    adapter = GNNAdapter(
        FixedClusterer(), 1, 1e-3, benchmark.embeddings, graph.edge_index,
        hidden_size=6, verbose=False,
    )
    return benchmark, graph, adapter

'''
 Verify that prediction passes the graph to the model and clusters the model's output.
'''
def test_gnn_predict_clusters_model_output(gnn_case, monkeypatch):
    benchmark, graph, adapter = gnn_case
    transformed = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    labels = np.array([1, 0, 1, 0], dtype=np.int_)
    forward = Mock(return_value=transformed)
    cluster = Mock(return_value=labels)
    monkeypatch.setattr(adapter.model, "forward", forward)
    monkeypatch.setattr(adapter.clusterer, "run", cluster)

    assert adapter.predict(benchmark) is labels

    forward.assert_called_once()
    embeddings, edge_index = forward.call_args.args
    torch.testing.assert_close(embeddings, torch.from_numpy(benchmark.embeddings))
    torch.testing.assert_close(edge_index, torch.as_tensor(graph.edge_index))
    cluster.assert_called_once()
    np.testing.assert_array_equal(cluster.call_args.args[0], transformed.numpy())
    np.testing.assert_array_equal(adapter.predictions.embeddings, transformed.numpy())
    assert adapter.predictions.labels is labels


'''
 Verify that the adapter gives the triplet loss the requested rows from the model output.
'''
def test_gnn_learn_passes_the_selected_triplet_rows_to_the_loss(gnn_case, monkeypatch):
    benchmark, _, adapter = gnn_case
    transformed = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    monkeypatch.setattr(adapter.model, "forward", Mock(return_value=transformed))
    evaluator = TripletEval(shuffle_data=False, preservation_weight=0)
    evaluator.setup_data(benchmark)
    evaluator.dataset.append_data([(2, 0, 3)])
    evaluator.setup_loader()
    loss_fn = Mock(return_value=transformed[2].mean())
    monkeypatch.setattr(evaluator, "triplet_loss_fn", loss_fn)

    assert adapter.learn(evaluator) == [7.0]

    loss_fn.assert_called_once()
    anchor, positive, negative = loss_fn.call_args.args
    torch.testing.assert_close(anchor, transformed[2:3])
    torch.testing.assert_close(positive, transformed[0:1])
    torch.testing.assert_close(negative, transformed[3:4])

'''
    Verify that an initialized round with zero feedback skips the optimizer step.
'''
def test_gnn_learn_skips_an_empty_feedback_round(gnn_case, monkeypatch):
    benchmark, _, adapter = gnn_case
    benchmark.true_labels = np.array([0, 0, 1, 1])
    benchmark.test_items = set()
    adapter.setup_predictions(benchmark)
    evaluator = TripletEval(shuffle_data=False)
    evaluator.update(adapter.predictions, benchmark)
    step = Mock()
    monkeypatch.setattr(adapter.optimizer, "step", step)

    assert len(evaluator.dataset) == 0
    assert adapter.learn(evaluator) == []
    step.assert_not_called()

'''
    Verify that the adapter rejects malformed edge arrays and invalid node IDs.
'''
@pytest.mark.parametrize("edge_index, error", [
    pytest.param([0, 1], "edge_index must have shape", id="wrong-shape"),
    pytest.param([[0], [-1]], "outside the embeddings array", id="negative-index"),
    pytest.param([[0], [4]], "outside the embeddings array", id="past-last-node"),
])
def test_gnn_rejects_invalid_edge_indices(edge_index, error):
    benchmark = make_embedding_benchmark()

    with pytest.raises(ValueError, match=error):
        GNNAdapter(FixedClusterer(), 1, 1e-3, benchmark.embeddings, np.array(edge_index))


'''
    tests the projection adapter to see if it projects onto each specified direction only once
'''
def test_projection_adapter_applies_feedback_direction_only_once():
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    adapter = ProjectionAdapter(
        FixedClusterer(), 1, 1e-3, embeddings.numpy(), hidden_size=4, dropout=0, verbose=False
    )
    indices = torch.tensor([0])
    closer = torch.tensor([True])

    first_outputs = adapter.embed_call(embeddings, indices, torch.tensor([1]), closer)
    first_matrix = adapter.projection_matrix.clone()
    adapter.embed_call(embeddings, indices, torch.tensor([1]), closer)

    assert first_outputs[0].shape == (1, 2)
    assert adapter.directions == 1
    assert torch.equal(adapter.projection_matrix, first_matrix)

'''
    tests the functionality of the SAE adapter and its penalty
'''
def test_sae_adapter_emits_and_resets_its_cumulative_penalty():
    benchmark = make_embedding_benchmark()
    adapter = SAEAdapter(
        FixedClusterer(), 1, 1e-3, benchmark.embeddings,
        hidden_size=6, key_features_size=2, verbose=False,
    )

    encoded = adapter.embed_call(torch.as_tensor(benchmark.embeddings))
    penalty = adapter.penalty()

    assert encoded.shape == (4, 2)
    assert torch.isfinite(penalty)
    assert penalty.item() >= 0
    assert adapter.penalty() == 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
