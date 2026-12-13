"""Unit tests for compare_results.py: dataset names, clustering labels, reading reference-model files,
finding run folders, and the chart + summary table it writes. All on small hand-made files in tmp_path.

Run:  python -m pytest tests/llm_experimentation/unit/test_compare_results.py
"""

import csv
import json

import pytest

import compare_results as cr
import helpers  # noqa: F401  (puts llm_experimentation/ on sys.path)

ROWS = [{"round": 0, "ari": 0.0, "test_ari": 0.0}, {"round": 1, "ari": 0.5, "test_ari": 0.4}]


def write_reference(path, model="triplet", clusterer="kmeans", history=True):
    """A minimal experiments/run_benchmarks.py JSON file with one benchmark entry."""
    entry = {"test": {"model": model, "clusterer": clusterer, "k": 2}, "description": "red and blue"}
    if history:
        entry["history"] = ROWS
    path.write_text(json.dumps({"benchmark1": entry}), encoding="utf-8")
    return path


def write_run(folder, strategy="schema", clusters="auto", history=True):
    """A minimal LLM run folder: run_config.json and (optionally) history.csv."""
    folder.mkdir(parents=True)
    cfg = {"column": "color", "categories": ["red", "blue"], "inputs": "image", "model": "fake",
           "strategy": strategy, "clusters": clusters, "dry_run": True}
    (folder / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if history:
        with (folder / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["round", "ari", "test_ari"])
            w.writeheader()
            w.writerows(ROWS)


def test_dataset_name():
    assert cr.dataset_name({"column": "color", "categories": ["red", "blue"]}) == "color_red-blue"
    assert cr.dataset_name({"column": "color", "categories": None}) == "color_all"


@pytest.mark.parametrize("strategy, clusters, setting", [
    ("schema", "auto", "HDBSCAN"), ("open", "k", "k-means, k=2"),
    ("direct", "auto", "LLM picks the number of groups"), ("direct", "k", "exactly 2 groups"),
])
def test_llm_setting(strategy, clusters, setting):
    assert cr.llm_setting({"strategy": strategy, "clusters": clusters, "k": 2}) == setting


def test_read_reference(tmp_path):
    ref = cr.read_reference(write_reference(tmp_path / "a.json"), "benchmark1")
    assert ref["label"] == "Triplet learning model, k-means, k=2" and ref["fixed_k"] and len(ref["rows"]) == 2
    ref = cr.read_reference(write_reference(tmp_path / "b.json", "contrastive", "hdbscan"), "benchmark1")
    assert ref["label"] == "Contrastive loss model, HDBSCAN" and not ref["fixed_k"]


def test_read_reference_default_clusterer_is_kmeans(tmp_path):
    assert cr.read_reference(write_reference(tmp_path / "a.json", clusterer=None), "benchmark1")["fixed_k"]


def test_read_reference_needs_history(tmp_path):
    with pytest.raises(SystemExit, match="no per-round history"):
        cr.read_reference(write_reference(tmp_path / "a.json", history=False), "benchmark1")


def test_find_runs_skips_folders_without_history(tmp_path, monkeypatch):
    write_run(tmp_path / "done", "open", "k")
    write_run(tmp_path / "empty", history=False)
    monkeypatch.setattr(cr, "RESULTS", tmp_path)
    runs = cr.find_runs()
    assert [r["dir"] for r in runs] == ["done"]
    assert runs[0]["label"] == "open strategy, k-means, k=2 (done)" and runs[0]["dataset"] == "color_red-blue"


def test_main_writes_chart_and_summary_kmeans_first(tmp_path, monkeypatch):
    write_run(tmp_path / "s_auto", "schema", "auto")
    write_run(tmp_path / "s_k", "schema", "k")
    refs = [write_reference(tmp_path / "h.json", clusterer="hdbscan"), write_reference(tmp_path / "k.json")]
    monkeypatch.setattr(cr, "RESULTS", tmp_path)
    cr.main(["--include-dry-runs", "--reference", *map(str, refs)])
    with (tmp_path / "color_red-blue_summary.csv").open(encoding="utf-8") as f:
        series = [r["series"] for r in csv.DictReader(f)]
    assert series == ["Triplet learning model, k-means, k=2", "Triplet learning model, HDBSCAN",
                      "LLM schema strategy, k-means, k=2 (s_k)", "LLM schema strategy, HDBSCAN (s_auto)"]
    assert (tmp_path / "color_red-blue_strategy_comparison.png").exists()


def test_main_name_and_per_strategy_charts(tmp_path, monkeypatch):
    write_run(tmp_path / "o_k", "open", "k")
    monkeypatch.setattr(cr, "RESULTS", tmp_path)
    cr.main(["--include-dry-runs", "--name", "bench1", "--per-strategy"])
    assert (tmp_path / "bench1_strategy_comparison.png").exists() and (tmp_path / "bench1_summary.csv").exists()
    assert [p.name for p in (tmp_path / "llm_strategy_charts").iterdir()] == ["bench1_open.png"]
