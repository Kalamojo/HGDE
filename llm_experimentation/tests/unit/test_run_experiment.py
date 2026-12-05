"""Unit tests for run_experiment.py: the flags, the default output folder, the --resume check, and the
guard against writing over an earlier run. None of them load data or call an LLM.

Run:  python -m pytest llm_experimentation/tests/unit/test_run_experiment.py
"""

import json

import pytest

import helpers  # noqa: F401  (puts llm_experimentation/ on sys.path)
import run_experiment


def test_parse_args_defaults():
    a = run_experiment.parse_args([])
    assert (a.strategy, a.clusters, a.model, a.inputs, a.categories, a.rounds) == \
           ("schema", "auto", "sonnet", "image", ["red", "blue"], 30)


@pytest.mark.parametrize("flags, name", [
    ([], "color_red-blue_image_sonnet"),
    (["--strategy", "open", "--clusters", "k"], "color_red-blue_image_sonnet_open_k"),
    (["--strategy", "direct", "--inputs", "image+text"], "color_red-blue_image_text_sonnet_direct"),
    (["--categories", "all"], "color_all_image_sonnet"),
])
def test_default_output_dir(flags, name):
    out = run_experiment.default_output_dir(run_experiment.parse_args(flags))
    assert out.name == name and out.parent.name == "llm_experimentation"


def test_resume_needs_a_saved_run(tmp_path):
    with pytest.raises(SystemExit, match="no run_config.json"):
        run_experiment.check_resumable(tmp_path, run_experiment.parse_args([]))


def test_resume_refuses_changed_settings(tmp_path):
    old = vars(run_experiment.parse_args([]))
    (tmp_path / "run_config.json").write_text(json.dumps({**old, "output_dir": None}), encoding="utf-8")
    run_experiment.check_resumable(tmp_path, run_experiment.parse_args(["--rounds", "50"]))   # rounds may change
    with pytest.raises(SystemExit, match="strategy was 'schema', now 'open'"):
        run_experiment.check_resumable(tmp_path, run_experiment.parse_args(["--strategy", "open"]))


def test_main_will_not_overwrite_an_earlier_run(tmp_path):
    (tmp_path / "history.csv").write_text("round\n0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already has results"):
        run_experiment.main(["--dry-run", "--output-dir", str(tmp_path)])
