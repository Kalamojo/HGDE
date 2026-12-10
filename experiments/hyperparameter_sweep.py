# Testing hyperparameters for benchmarks

import argparse
import subprocess
import sys
import json
import csv
from pathlib import Path
from statistics import mean
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SCRIPT = REPO_ROOT / "experiments" / "run_benchmarks.py"

# Current baseline hyperparameters from previous sweep
BASELINE = {
    "lr": 0.003,
    "epochs": 10,
    "rounds": 10,
    "hidden_size": 128,
    "scaling_factor": 0.05,
    "batch_size": 32,
    "preservation_weight": 0.5,
    "margin": 0.2,
    "triplets_per_round": 64,
    "normalize_embeddings": False
}

# Hyperparameter values to experiment with
SWEEP = {
    "lr": [0.0001, 0.0005, 0.001, 0.003],
    "epochs": [5, 10, 20],
    "rounds": [10, 20, 50],
    "hidden_size": [128, 256, 512, 1024, 2048, 4096, 8192],
    "scaling_factor": [0.005, 0.01, 0.025, 0.05],
    "batch_size": [8, 16, 32],
    "preservation_weight": [0.1, 0.5, 1.0, 5.0, 10.0],
    "margin": [0.1, 0.2, 0.3, 0.5],
    "triplets_per_round": [16, 32, 64],
    "normalize_embeddings": [True, False]
}


def run_experiment(name, config, seed, output_dir):
    output_file = output_dir / f"{name}_seed{seed}.json"

    command = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--model", "triplet",
        "--eval", "triplet",
        "--clusterer", "kmeans",
        "--simple",
        "--seed", str(seed),
        "--save_file", str(output_file)
    ]

    for parameter, value in config.items():
        if isinstance(value, bool):         # on/off flags (--normalize_embeddings) take no value
            command += [f"--{parameter}"] if value else []
            continue
        command.extend([f"--{parameter}", str(value)])

    print(f"\nRunning {name}, seed={seed}", flush=True)

    subprocess.run(command, cwd=REPO_ROOT, check=True)

    with open(output_file, encoding="utf-8") as f:
        results = json.load(f)

    benchmarks = list(results.values())

    row = {
        "experiment": name,
        "seed": seed,
        **config,
        "mean_final_ari": mean(
            b["final_metrics"]["ari"] for b in benchmarks
        ),
        "mean_final_test_ari": mean(
            b["final_metrics"]["test_ari"] for b in benchmarks
        ),
        "mean_final_test_pair_auc": mean(
            b["final_metrics"]["test_pair_auc"] for b in benchmarks
        ),
        "mean_final_test_pairwise_f1": mean(
            b["final_metrics"]["test_pairwise_f1"]
            for b in benchmarks
        ),
        "mean_test_ari_across_rounds": mean(
            mean(r["test_ari"] for r in b["history"])
            for b in benchmarks
        )
    }

    # Save individual benchmark results in summary
    for benchmark, data in results.items():
        row[f"{benchmark}_test_ari"] = (
            data["final_metrics"]["test_ari"]
        )

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameter", choices=SWEEP.keys())
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--verbose", type=bool, default=True)
    args = parser.parse_args()

    output_dir = (
        REPO_ROOT / "results" / "triplet_sweep"
        / (args.parameter or "all")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = [("baseline", BASELINE.copy())]

    selected = [args.parameter] if args.parameter else SWEEP

    # Change only one hyperparameter per experiment
    for parameter in selected:
        for value in SWEEP[parameter]:
            if value == BASELINE[parameter]:
                continue

            config = BASELINE.copy()
            config[parameter] = value

            experiments.append(
                (f"{parameter}_{value}", config)
            )

    summary_file = output_dir / "summary.csv"
    rows = []

    tqdm_loader = tqdm(
        experiments, unit="experiment", disable=not args.seeds
    )
    for name, config in tqdm_loader:
        for seed in args.seeds:
            row = run_experiment(
                name, config, seed, output_dir
            )
            rows.append(row)

            # Update summary after every completed experiment
            with open(summary_file, "w", newline="",
                      encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=rows[0].keys()
                )
                writer.writeheader()
                writer.writerows(rows)

    # Rank configurations by mean final held-out ARI
    rankings = []

    for name, _ in experiments:
        score = mean(
            r["mean_final_test_ari"]
            for r in rows if r["experiment"] == name
        )
        rankings.append((name, score))

    rankings.sort(key=lambda x: x[1], reverse=True)

    print("\n=== Hyperparameter sweep results ===")

    for name, score in rankings:
        print(f"{name:35s} Test ARI: {score:.4f}")

    print(f"\nSummary saved to {summary_file}")


if __name__ == "__main__":
    main()
