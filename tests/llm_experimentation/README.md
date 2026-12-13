# LLM-baseline tests

All offline: no Bedrock calls, no cost. From the repo root:

```powershell
python -m pytest tests/llm_experimentation/unit          # unit tests, a few seconds
python -m pytest tests/llm_experimentation               # + the integration test (whole dry runs), about 40 s
python -m pytest tests/llm_experimentation/unit/test_llm.py      # one file
```

`helpers.py` has `make_toy_sel` (30 synthetic items, no database), `ScriptedClient` (an LLM whose
replies the test chooses) and `make_strategy`. `conftest.py` has the `toy_sel` and `needs_real_data`
fixtures. Tests that need the real Pokémon data are skipped without it.

The `test_shared_*` files test the parts of `src/utils` the LLM runs depend on (the test split, the
feedback, the metrics). They add to John's `tests/test_*.py` files for the same code rather than repeat
them, and are named `test_shared_*` so pytest does not confuse them with those files.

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
| `unit/test_compare_results.py` | `compare_results.py` | dataset names, clustering labels, reading reference files, finding runs, the chart + summary (k-means first), `--name` and the per-strategy charts |
| `unit/test_summarize_methods.py` | `summarize_methods.py` | `pct`, refuses schema runs, the round-by-round printout |
| `unit/test_check_models.py` | `check_models.py` | `ping` reports OK or FAIL without raising |
| `unit/test_shared_metrics.py` | `src/utils/metrics.py` | contingency table, pairwise P/R (= listing every pair), `sample_pairs`, `pair_auc` (= comparing every pair), `compute_metrics`, test ARI in `all_metrics` |
| `unit/test_shared_state.py` | `src/utils/state.py` | `ClusterState`'s AUC pairs and `log_results` (incl. `personalization`) |
| `unit/test_shared_benchmarks.py` | `src/utils/data/benchmarks.py` | the test split: size, same seed = same split, `build_clusters` leaves test items out |
| `unit/test_shared_eval.py` | `src/utils/eval.py` | the feedback: test items never in it, one item moved per round, same seed = same feedback, none once perfect |

## Integration test

`integration/test_end_to_end.py` is not a unit test: it runs each strategy end to end (fake LLM, the real
261 red + blue items), then `summarize_methods.py` and `compare_results.py` on the output. It checks that
`--resume` = an uninterrupted run, no test item is ever in feedback, and no Pokémon name reaches a prompt.
