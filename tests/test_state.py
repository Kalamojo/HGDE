from types import SimpleNamespace
import csv
import json
import pytest

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import numpy as np

from src.utils.adapters import EmbeddingAdapter
from src.utils.state import ClusterState


class NoOpEval:
    def setup_data(self, benchmark):
        self.benchmark = benchmark

    def update(self, predictions, benchmark):
        self.benchmark = benchmark
        self.last_predictions = predictions


class FixedAdapter(EmbeddingAdapter):
    def __init__(self, labels):
        super().__init__(verbose=False)
        self.labels = labels

    def setup_predictions(self, benchmark):
        self.predictions.update_labels(self.labels.copy())
        self.predictions.update_embeddings(benchmark.embeddings.copy())

    def learn(self, eval):
        self.last_eval = eval
        return [0.25]

    def predict(self, benchmark):
        self.predictions.update_labels(self.labels.copy())
        self.predictions.update_embeddings(benchmark.embeddings.copy())
        return self.labels


def make_benchmark():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    return SimpleNamespace(
        embeddings=embeddings,
        true_labels=np.array([0, 0, 1, 1]),
        unique_labels=np.array([0, 1]),
        test_mask=None,
        ids=np.array([10, 11, 12, 13]),
        table_name="synthetic",
        vector_col="vector",
        label_col="category",
    )

'''
    tests the full pipeline with dummy versions of everything
'''
def test_full_recluster_records_metrics_and_saves_visualization_bundle(tmp_path):
    benchmark = make_benchmark()
    adapter = FixedAdapter(benchmark.true_labels.astype(np.int_))
    state = ClusterState(benchmark, NoOpEval(), adapter, verbose=False)

    metrics, best_metrics, best_iteration = state.full_recluster(1)

    assert metrics["round"] == 1
    assert metrics["ari"] == 1.0
    assert metrics["loss"] == 0.25
    assert best_metrics["ari"] == 1.0
    assert best_iteration["round"] == 1
    assert len(state.history) == 1

    benchmark.test_mask = np.zeros(4, dtype=bool)
    output_dir = state.save_visualization_data(tmp_path, {"seed": 3})

    assert np.array_equal(np.load(output_dir / "baseline_embeddings.npy"), benchmark.embeddings)
    assert np.array_equal(np.load(output_dir / "transformed_embeddings.npy"), benchmark.embeddings)
    manifest = json.loads((output_dir / "visualization.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "synthetic"
    assert manifest["run_settings"] == {"seed": 3}
    with (output_dir / "assignments.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4
    assert [row["item_id"] for row in rows] == ["10", "11", "12", "13"]

def test_full_recluster_records_metrics_and_saves_visualization_bundle_with_multiple_rounds(tmp_path):
    benchmark = make_benchmark()
    adapter = FixedAdapter(benchmark.true_labels.astype(np.int_))
    state = ClusterState(benchmark, NoOpEval(), adapter, verbose=False)

    metrics, best_metrics, best_iteration = state.full_recluster(3)

    assert metrics["round"] == 3
    assert metrics["ari"] == 1.0
    assert metrics["loss"] == 0.25
    assert best_metrics["ari"] == 1.0
    assert best_iteration["round"] == 1
    assert len(state.history) == 3

    benchmark.test_mask = np.zeros(4, dtype=bool)
    output_dir = state.save_visualization_data(tmp_path, {"seed": 3})

    assert np.array_equal(np.load(output_dir / "baseline_embeddings.npy"), benchmark.embeddings)
    assert np.array_equal(np.load(output_dir / "transformed_embeddings.npy"), benchmark.embeddings)
    manifest = json.loads((output_dir / "visualization.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "synthetic"
    assert manifest["run_settings"] == {"seed": 3}
    with (output_dir / "assignments.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4
    assert [row["item_id"] for row in rows] == ["10", "11", "12", "13"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))