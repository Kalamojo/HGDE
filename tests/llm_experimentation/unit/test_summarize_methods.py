"""Unit tests for summarize_methods.py: the percentage helper and the round-by-round printout, on a tiny
hand-made open run folder (no LLM, no data).

Run:  python -m pytest tests/llm_experimentation/unit/test_summarize_methods.py
"""

import csv
import json

import pytest

import helpers  # noqa: F401  (puts llm_experimentation/ on sys.path)
import summarize_methods as sm


def make_run(d, strategy="open"):
    """Round 0 plus one feedback round, with one tested draft."""
    d.mkdir()
    cfg = {"strategy": strategy, "model_id": "fake", "inputs": "image", "drafts": 3}
    (d / "run_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with (d / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["round", "test_ari", "all_triplets_satisfied", "new_triplets_after"])
        w.writeheader()
        w.writerows([{"round": 0, "test_ari": 0.1, "all_triplets_satisfied": "", "new_triplets_after": ""},
                     {"round": 1, "test_ari": 0.9, "all_triplets_satisfied": 0.75, "new_triplets_after": 1.0}])
    edits = [{"round": 1, "name": "item_007", "target_cluster": 1, "changes": {
        "drafts": [{"draft": 1, "sat_all": 0.5, "sat_new": 0.25}], "satisfied_before": {"all": 0.1, "new": 0.0},
        "committed": "draft 1", "approach": "group by main colour"}}]
    (d / "edits.json").write_text(json.dumps(edits), encoding="utf-8")
    for r, approach in ((0, "first guess"), (1, "group by main colour")):
        (d / f"schema_round_{r:02d}.json").write_text(json.dumps({"approach": approach}), encoding="utf-8")
    return d


def test_pct():
    assert sm.pct(0.25) == "25%" and sm.pct("1.0") == "100%" and sm.pct("") == "-" and sm.pct(None) == "-"


def test_refuses_a_schema_run(tmp_path):
    with pytest.raises(SystemExit, match="for open or direct runs"):
        sm.main([str(make_run(tmp_path / "run", "schema"))])


def test_prints_each_round(tmp_path, capsys):
    sm.main([str(make_run(tmp_path / "run"))])
    out = capsys.readouterr().out
    assert "Round 0: test ARI 0.100" in out and "approach: first guess" in out
    assert "Round 1: anchor item_007 (to cluster 1) | test ARI 0.900" in out
    assert "before 10%/0%, after 75%/100%" in out and "d1 50%/25% | committed: draft 1" in out
