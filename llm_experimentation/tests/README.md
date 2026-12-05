# Tests

<<<<<<< HEAD
All offline: no Bedrock calls, no cost.

```powershell
python -m pytest llm_experimentation/tests/unit     # a few seconds
python -m pytest llm_experimentation/tests          # + the end-to-end dry runs, about 80 s
```

`helpers.py` has `make_toy_sel` (30 synthetic items, no database) and `ScriptedClient` (an LLM whose
replies the test chooses). Tests that need the real Pokémon data are skipped without it.

| file | covers |
|---|---|
| `unit/test_metrics.py` | `src/utils/metrics.py`: contingency table, pairwise P/R (= listing every pair), `sample_pairs`, `pair_auc` (= comparing every pair), `compute_metrics`, test ARI in `all_metrics` |
| `unit/test_state.py` | `src/utils/state.py`: `ClusterState`'s AUC pairs and `log_results` |
| `unit/test_benchmarks.py` | `src/utils/data/benchmarks.py`: the test split; test items never in feedback; same seed = same feedback; none once perfect |
| `unit/test_data.py` | `select_items` = run_benchmarks.py's benchmark1, name redaction, `next_feedback` |
| `unit/test_harness.py` | `Harness.run` saving and stopping, `StopRun`, `--resume` |
| `unit/test_llm.py` | `extract_json`, `JsonlCache`, the hint margin, `ask`'s retry, `draft_loop`, the budget stop |
| `unit/test_schema_strategy.py` | `vectorize`, `apply_revision`, missing scores retried then filled |
| `unit/test_open_strategy.py` | `check_method`, bad executor rows filled |
| `unit/test_direct_strategy.py` | `validate_grouping` (auto and k), groups ↔ vectors, an invalid reply keeps the grouping, auto vs k prompts |
| `integration/test_end_to_end.py` | a dry run of each strategy: resume = uninterrupted run, no test item in feedback, no Pokémon name in any prompt |
=======
All offline: no Bedrock calls, no cost. From the repo root:

```powershell
python -m pytest llm_experimentation/tests/unit          # unit tests, a few seconds
python -m pytest llm_experimentation/tests               # + the integration test (whole dry runs), about 40 s
python -m pytest llm_experimentation/tests/unit/test_llm.py      # one file
```

`helpers.py` has `make_toy_sel` (30 synthetic items, no database), `ScriptedClient` (an LLM whose
replies the test chooses) and `make_strategy`. `conftest.py` has the `toy_sel` and `needs_real_data`
fixtures. Tests that need the real Pokémon data are skipped without it.

## Unit tests: one file per code file

Each test checks one unit (a function, or one behaviour of a class) on small hand-made inputs.

| file | code under test | covers |
|---|---|---|
| `unit/test_data.py` | `llm_cluster/data.py` | `select_items` = run_benchmarks.py's benchmark1, name redaction, `next_feedback` |
| `unit/test_harness.py` | `llm_cluster/harness.py` | `Harness.run` saving and stopping, `StopRun`, `--resume` |
| `unit/test_llm.py` | `llm_cluster/llm.py` | `extract_json`, `JsonlCache`, the hint margin, `ask`'s retry, `draft_loop`, the budget stop |
| `unit/test_schema_strategy.py` | `llm_cluster/schema_strategy.py` | `vectorize`, `apply_revision`, missing scores retried then filled |
| `unit/test_open_strategy.py` | `llm_cluster/open_strategy.py` | `check_method`, bad executor rows filled, the prompt names the run's clusterer (HDBSCAN or k-means) |
| `unit/test_direct_strategy.py` | `llm_cluster/direct_strategy.py` | `validate_grouping` (auto and k), groups ↔ vectors, an invalid reply keeps the grouping, auto vs k prompts |
| `unit/test_run_experiment.py` | `run_experiment.py` | flag defaults, the default output folder, the `--resume` checks, no overwriting an earlier run |
| `unit/test_compare_results.py` | `compare_results.py` | dataset names, clustering labels, reading reference files, finding runs, the chart + summary (k-means first) |
| `unit/test_summarize_methods.py` | `summarize_methods.py` | `pct`, refuses schema runs, the round-by-round printout |
| `unit/test_check_models.py` | `check_models.py` | `ping` reports OK or FAIL without raising |
| `unit/test_metrics.py` | `src/utils/metrics.py` | contingency table, pairwise P/R (= listing every pair), `sample_pairs`, `pair_auc` (= comparing every pair), `compute_metrics`, test ARI in `all_metrics` |
| `unit/test_state.py` | `src/utils/state.py` | `ClusterState`'s AUC pairs and `log_results` (incl. `personalization`) |
| `unit/test_benchmarks.py` | `src/utils/data/benchmarks.py` | the test split; test items never in feedback; same seed = same feedback; none once perfect |

## Integration test

`integration/test_end_to_end.py` is not a unit test: it runs each strategy end to end (fake LLM, the real
261 red + blue items), then `summarize_methods.py` and `compare_results.py` on the output. It checks that
`--resume` = an uninterrupted run, no test item is ever in feedback, and no Pokémon name reaches a prompt.
>>>>>>> main
