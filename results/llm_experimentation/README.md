# LLM baseline results

The runs, charts and summary table of the LLM baseline. The code that made them, and what every
setting means, is in [llm_experimentation/](../../llm_experimentation/README.md).

All runs use Claude Sonnet 4.6 on Amazon Bedrock, image inputs, seed 0, 20% of items held out (never
in feedback), and up to 32 feedback triplets per round. Folder names read
`<benchmark>_<colours>_sonnet46_<strategy>_<clustering>[_unfinished | _empty]`.

## Benchmark 1: red vs. blue (261 Pokémon, 52 held out), 20 rounds each

| Folder | Strategy | Clustering | Best / final test ARI | Cost |
|---|---|---|---|---|
| `benchmark1_red-blue_sonnet46_schema_kmeans` | schema | k-means, k = 2 | 1.00 / 0.85 | $5.24 |
| `benchmark1_red-blue_sonnet46_schema_hdbscan` | schema | HDBSCAN | 0.05 / 0.03 | $2.41 |
| `benchmark1_red-blue_sonnet46_open_kmeans` | open | k-means, k = 2 | 1.00 / 0.78 | $6.60 |
| `benchmark1_red-blue_sonnet46_open_hdbscan` | open | HDBSCAN | 0.14 / 0.01 | $8.87 |
| `benchmark1_red-blue_sonnet46_direct_2groups` | direct | the LLM makes exactly 2 groups | 0.37 / 0.32 | $2.34 |
| `benchmark1_red-blue_sonnet46_direct_llm-picks-groups` | direct | the LLM picks the number of groups | 0.33 / 0.31 | $2.47 |

Direct never uses a clustering algorithm: the LLM's groups are the clusters.

Charts and table made from these six runs plus the triplet learning and contrastive loss models:

- `comparison_color_red-blue.png`: every method on one chart (ARI on all items, and test ARI).
  Colour = method; solid line = a fixed number of groups (k-means / exactly 2), dotted = HDBSCAN or the
  LLM picks the number.
- `per_method/`: one chart per method, k-means vs HDBSCAN.
- `summary_color_red-blue.csv`: per run, start and final ARI and test ARI, the best test ARI and its round,
  the first round reaching ARI 0.95, the final test pair AUC and the total cost.

## Benchmark 6: red, blue, green and brown (533 Pokémon), not all finished

| Folder | Strategy | Clustering | Rounds saved | Best / final test ARI | Cost |
|---|---|---|---|---|---|
| `benchmark6_red-blue-green-brown_sonnet46_schema_kmeans` | schema | k-means, k = 4 | 20 of 20 | 0.76 / 0.25 | $8.87 |
| `..._open_kmeans_unfinished` | open | k-means, k = 4 | 18 of 20 | 0.76 / 0.60 | $13.01 |
| `..._schema_hdbscan_unfinished` | schema | HDBSCAN | 4 of 20 | 0.05 / 0.03 | $2.42 |
| `..._open_hdbscan_empty` | open | HDBSCAN | none | - | - |
| `..._direct_4groups_empty` | direct | exactly 4 groups | none | - | - |

- `_unfinished`: stopped early by Bedrock's daily token limit (open) or dropped after the first rounds
  showed the same pattern as benchmark 1 (schema with HDBSCAN).
- `_empty`: no round was saved. Open with HDBSCAN was stopped by rate limits before round 0. Direct failed
  at round 0: both of the LLM's groupings listed some Pokémon in more than one group, which is invalid.
  The folder keeps `run_config.json` and `llm_calls.jsonl`, the record of those replies.

No charts were made for benchmark 6.

## What is inside a run folder

`run_config.json` (every setting), `history.csv` (metrics and cost per round), `edits.json` (each round's
feedback and what the LLM changed), the state and vectors of every round, `assignments.csv`, the feedback,
and `llm_calls.jsonl` (every prompt and reply). The full table is in
[llm_experimentation/README.md, "Outputs"](../../llm_experimentation/README.md#outputs-one-folder-per-run).

## Regenerating the charts and table

From the repo root:

```
python llm_experimentation/compare_results.py --config color_red-blue --per-method --reference results/benchmark_results/jay_hdbscan.json results/benchmark_results/jay_kmeans.json results/benchmark_results/john_hdbscan.json results/benchmark_results/john_kmeans.json
```

A round-by-round account of what the LLM decided in an open or direct run:

```
python llm_experimentation/summarize_methods.py results/llm_experimentation/benchmark1_red-blue_sonnet46_open_kmeans
```

The folders were renamed after the runs, so to continue one with `--resume`, pass its folder:
`--output-dir results/llm_experimentation/<folder> --resume`, with the same settings as its `run_config.json`.
