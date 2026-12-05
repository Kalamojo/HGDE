<<<<<<< HEAD
"""Whole dry runs through run_experiment.main (fake LLM, the 261 red + blue items, no Bedrock calls), and --resume
continuing exactly like an uninterrupted run."""
=======
"""Integration test (not a unit test): whole dry runs of each strategy through run_experiment.main, with the
fake LLM on the real 261 red + blue items (no Bedrock calls), then summarize_methods.py and compare_results.py
on the output. Checks that --resume continues exactly like an uninterrupted run, that no held-out item is
ever in the feedback, and that no Pokémon name reaches any prompt. Skipped without the Pokémon data.

Run:  python -m pytest llm_experimentation/tests/integration      (about 30 s)
"""
>>>>>>> main

import json
import re

import numpy as np
import pytest

<<<<<<< HEAD
=======
import compare_results
>>>>>>> main
import helpers  # noqa: F401
import run_experiment
import summarize_methods
from llm_cluster.data import select_items


@pytest.mark.parametrize("strategy", ["schema", "open", "direct"])
<<<<<<< HEAD
def test_dry_run_and_resume(strategy, tmp_path, needs_real_data):
=======
def test_dry_run_and_resume(strategy, tmp_path, needs_real_data, monkeypatch):
>>>>>>> main
    common = ["--dry-run", "--strategy", strategy, "--workers", "1"]
    run_experiment.main(common + ["--rounds", "3", "--output-dir", str(tmp_path / "full")])
    run_experiment.main(common + ["--rounds", "2", "--output-dir", str(tmp_path / "split")])
    run_experiment.main(common + ["--rounds", "3", "--output-dir", str(tmp_path / "split"), "--resume"])

    # resuming gives the same feedback as never stopping
    full = np.load(tmp_path / "full" / "triplets.npy")
    assert len(full) and np.array_equal(full, np.load(tmp_path / "split" / "triplets.npy"))

    # held-out items never appear in feedback, and no Pokémon name ever reaches the LLM
    sel = select_items("color", ["red", "blue"], 0, 0.2)
    assert not sel.test_mask[full].any()
    names = {it.name.lower() for it in sel.items if len(it.name) >= 4}
    for line in (tmp_path / "full" / "llm_calls.jsonl").open(encoding="utf-8"):
        words = set(re.sub(r"\W+", " ", json.loads(line)["prompt"].lower()).split())
        assert not words & names

    if strategy != "schema":
        summarize_methods.main([str(tmp_path / "full")])
<<<<<<< HEAD
=======

    # the charts and summary table are drawn from the run folders (here: full and split)
    monkeypatch.setattr(compare_results, "RESULTS", tmp_path)
    compare_results.main(["--include-dry-runs", "--per-method"])
    summary = (tmp_path / "summary_color_red-blue.csv").read_text(encoding="utf-8")
    assert "(full)" in summary and "(split)" in summary and (tmp_path / "comparison_color_red-blue.png").exists()
>>>>>>> main
