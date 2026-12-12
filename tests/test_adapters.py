from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

from src.utils.adapters import (
    JayAdapter,
    JohnAdapter,
    ProjectionAdapter,
    SAEAdapter,
)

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
@pytest.mark.parametrize("adapter_type", [JohnAdapter, JayAdapter, ProjectionAdapter, SAEAdapter])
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