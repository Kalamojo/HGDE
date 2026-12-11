# This script does comparisons of the different models and creates visualizations for our final paper. The purpose is to compare the performance and results of each model.

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "experiments" / "run_benchmarks.py"
OUTPUT_DIR = ROOT / "results" / "model_comparison"
GRAPH_DIR = OUTPUT_DIR / "graphs"

# Model-specific and loss-specific hyperparameters.
JAYNET = {"model": "triplet", "scaling_factor": 0.05}
JOHNNET = {"model": "contrastive", "dropout": 0.1}
TRIPLET = {
    "eval": "triplet", "margin": 0.2,
    "preservation_weight": 0.5, "triplets_per_round": 64,
}
CONTRASTIVE = {"eval": "contrastive", "l1_reg": 0.00005}

OPTIMIZED = {
    "jaynet_triplet": {
        **JAYNET, **TRIPLET, "lr": 0.003, "hidden_size": 128, "batch_size": 32,
    },
    "johnnet_contrastive": {
        **JOHNNET, **CONTRASTIVE, "lr": 0.00001, "hidden_size": 8192, "batch_size": 32,
    },
}

METRICS = [
    "ari", "test_ari", "test_pair_auc", "test_pairwise_f1",
    "homogeneity", "completeness", "personalization",
]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(name, config, seed, args, output_dir):
    output_file = output_dir / f"{name}_seed{seed}.json"
    command = [
        sys.executable, str(RUNNER),
        "--epochs", str(args.epochs), "--rounds", str(args.rounds),
        "--seed", str(seed), "--save_file", str(output_file),
    ]
    for key, value in config.items():
        command.extend([f"--{key}", str(value)])
    if args.simple:
        command.append("--simple")
    if args.clusterer:
        command.extend(["--clusterer", args.clusterer])
    if args.verbose:
        command.append("--verbose")

    print(f"\nRunning {name}, seed {seed}", flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    elapsed = time.perf_counter() - start

    data = json.loads(output_file.read_text(encoding="utf-8"))
    expected = {f"benchmark{i}" for i in range(1, 6 if args.simple else 16)}
    if set(data) != expected:
        raise ValueError(f"Missing or unexpected benchmarks in {output_file}")

    run = {
        "experiment": name, "seed": seed,
        "hidden_size": config["hidden_size"],
        "parameters": 2049 * config["hidden_size"] + 1024,
        "runtime_seconds": elapsed,
    }
    benchmark_rows = []
    for benchmark, result in data.items():
        history = result["history"]
        if [row["round"] for row in history] != list(range(1, args.rounds + 1)):
            raise ValueError(f"Incomplete feedback history: {name}, {benchmark}")
        final = result["final_metrics"]
        benchmark_rows.append({
            "experiment": name, "seed": seed, "benchmark": benchmark,
            "description": result["description"],
            **{metric: final[metric] for metric in METRICS},
            "mean_test_ari_across_rounds": mean(row["test_ari"] for row in history),
        })

    for metric in METRICS:
        run[f"mean_final_{metric}"] = mean(row[metric] for row in benchmark_rows)
    run["mean_test_ari_across_rounds"] = mean(
        row["mean_test_ari_across_rounds"] for row in benchmark_rows
    )

    curve_rows = [
        {
            "experiment": name, "seed": seed, "round": r + 1,
            "mean_test_ari": mean(b["history"][r]["test_ari"] for b in data.values()),
            "mean_test_pair_auc": mean(b["history"][r]["test_pair_auc"] for b in data.values()),
            "mean_test_pairwise_f1": mean(b["history"][r]["test_pairwise_f1"] for b in data.values()),
        }
        for r in range(args.rounds)
    ]
    return run, benchmark_rows, curve_rows


def summarize(runs):
    summary = []
    for name in dict.fromkeys(row["experiment"] for row in runs):
        group = [row for row in runs if row["experiment"] == name]
        row = {"experiment": name, "num_seeds": len(group)}
        row["hidden_size"] = group[0]["hidden_size"]
        row["parameters"] = group[0]["parameters"]
        for key in group[0]:
            if key in ("experiment", "seed", "hidden_size", "parameters"):
                continue
            values = [run[key] for run in group]
            row[key] = mean(values)
            row[f"std_{key}"] = stdev(values) if len(values) > 1 else ""
        summary.append(row)
    return sorted(summary, key=lambda row: row["mean_final_test_ari"], reverse=True)


# Metrics plotted together use comparable, dimensionless scores.
PLOT_METRICS = {
    "mean_final_ari": "Overall ARI",
    "mean_final_test_ari": "Test ARI",
    "mean_final_test_pair_auc": "Test pair AUC",
    "mean_final_test_pairwise_f1": "Test pairwise F1",
    "mean_test_ari_across_rounds": "Mean test ARI\nacross rounds",
}


def create_graphs(runs, benchmarks, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    graph_dir = GRAPH_DIR
    graph_dir.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(row["experiment"] for row in runs))
    labels = {
        "jaynet_triplet": "JayNet + Triplet",
        "johnnet_contrastive": "JohnNet + Contrastive",
        "jaynet_contrastive": "JayNet + Contrastive",
        "johnnet_triplet": "JohnNet + Triplet",
    }
    colors = dict(zip(names, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    n_seeds = len({row["seed"] for row in runs})
    subtitle = f"{n_seeds} seed(s); error bars/bands = ±1 sample SD across seeds" if n_seeds > 1 else "Single-seed results"

    def stats(values):
        return mean(values), stdev(values) if len(values) > 1 else 0.0

    def finish(fig, ax, filename, title, ylabel, score=False):
        ax.set_title(title + "\n" + subtitle, pad=12)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if score:
            low, high = ax.get_ylim()
            ax.set_ylim(min(-0.03, low), max(1.03, high))
            ax.axhline(0, linewidth=0.7, color="0.5")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                  ncol=min(2, len(names)), frameon=False)
        fig.tight_layout()
        fig.savefig(graph_dir / filename, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def grouped_bars(categories, get_values, filename, title, ylabel,
                     figsize=(11, 6)):
        fig, ax = plt.subplots(figsize=figsize)
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            values = [stats(get_values(name, category)) for category in categories]
            x = [j + (i - (len(names) - 1) / 2) * width
                 for j in range(len(categories))]
            ax.bar(x, [v[0] for v in values], width,
                   yerr=[v[1] for v in values] if n_seeds > 1 else None,
                   capsize=3, label=labels.get(name, name), color=colors[name])
        ax.set_xticks(range(len(categories)), list(categories.values()))
        finish(fig, ax, filename, title, ylabel, score=True)

    # 1. Final aggregate scores and average performance across rounds.
    grouped_bars(PLOT_METRICS,
                 lambda name, key: [r[key] for r in runs if r["experiment"] == name],
                 "overall_metrics.png", "Overall model comparison", "Score")

    # 2. Final held-out ARI for each individual benchmark.
    benchmark_names = sorted({r["benchmark"] for r in benchmarks},
                             key=lambda name: int(name.removeprefix("benchmark")))
    benchmark_labels = {name: "B" + name.removeprefix("benchmark")
                        for name in benchmark_names}
    grouped_bars(benchmark_labels,
                 lambda name, benchmark: [r["test_ari"] for r in benchmarks
                                          if r["experiment"] == name and r["benchmark"] == benchmark],
                 "benchmark_test_ari.png", "Final test ARI by benchmark", "Test ARI",
                 figsize=(max(10, len(benchmark_names) * 0.85), 6))

    # 3. Learning curves: one graph per held-out metric.
    for metric, label in [("mean_test_ari", "Test ARI"),
                          ("mean_test_pair_auc", "Test pair AUC"),
                          ("mean_test_pairwise_f1", "Test pairwise F1")]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in names:
            group = [r for r in curves if r["experiment"] == name]
            rounds = sorted({r["round"] for r in group})
            values = [stats([r[metric] for r in group if r["round"] == rnd])
                      for rnd in rounds]
            averages = [v[0] for v in values]
            ax.plot(rounds, averages, marker="o" if len(rounds) <= 20 else None,
                    label=labels.get(name, name), color=colors[name])
            if n_seeds > 1:
                ax.fill_between(rounds, [v[0] - v[1] for v in values],
                                [v[0] + v[1] for v in values],
                                color=colors[name], alpha=0.15)
        ax.set_xlabel("Feedback round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        finish(fig, ax, f"learning_{metric}.png", f"{label} across feedback rounds", label, score=True)

    # 4. Efficiency: separate axes/files because runtime and parameter count
    # have different units. Runtime includes the whole benchmark subprocess.
    for metric, title, ylabel, filename in [
        ("runtime_seconds", "Total benchmark runtime", "Seconds", "runtime.png"),
        ("parameters", "Trainable model parameters", "Parameters (millions)", "parameters.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, name in enumerate(names):
            avg, sd = stats([r[metric] for r in runs if r["experiment"] == name])
            if metric == "parameters":
                avg, sd = avg / 1e6, 0.0
            ax.bar(i, avg, width=0.6, label=labels.get(name, name), color=colors[name],
                   yerr=sd if metric == "runtime_seconds" and n_seeds > 1 else None,
                   capsize=4)
            ax.annotate(f"{avg:.2f}", (i, avg + sd), xytext=(0, 5),
                        textcoords="offset points", ha="center")
        ax.set_xticks([])
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.13, 0.01))
        finish(fig, ax, filename, title, ylabel)

    print(f"Graphs saved to {graph_dir}")


def plot_saved_results(output_dir):
    """Generate plots from completed runs without running any benchmarks."""
    def read_rows(filename, text_columns):
        path = output_dir / filename
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"No data in {path}")
        for row in rows:
            for key, value in row.items():
                if key not in text_columns:
                    row[key] = float(value)
            for key in ("seed", "round", "hidden_size", "parameters"):
                if key in row:
                    row[key] = int(row[key])
        return rows

    runs = read_rows("runs.csv", {"experiment"})
    benchmarks = read_rows("per_benchmark.csv", {"experiment", "benchmark", "description"})
    curves = read_rows("learning_curves.csv", {"experiment"})
    if len({r["experiment"] for r in runs}) < 2:
        raise ValueError("At least two completed model configurations are needed.")
    create_graphs(runs, benchmarks, curves)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["optimized", "ablation"], default="optimized")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--simple", action="store_true")
    parser.add_argument("--clusterer", choices=["kmeans", "hdbscan"], default=None)
    parser.add_argument("--ablation_hidden_size", type=int, default=512)
    parser.add_argument("--ablation_lr", type=float, default=0.001)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no_plots", action="store_true", help="Skip graph generation")
    parser.add_argument("--plot_only", nargs="?", const="latest", default=None,
                        help="Plot existing CSVs without retraining; optionally give a source results folder")
    args = parser.parse_args()
    if args.plot_only is not None:
        if args.no_plots:
            parser.error("--plot_only cannot be used with --no_plots")
        if args.plot_only == "latest":
            output_dir = OUTPUT_DIR
            required = ("runs.csv", "per_benchmark.csv", "learning_curves.csv")
            # Support existing timestamped results from the older script.
            if not all((output_dir / f).is_file() for f in required):
                base = OUTPUT_DIR / args.mode
                folders = sorted(p for p in base.glob("*") if p.is_dir() and
                                 all((p / f).is_file() for f in required))
                if not folders:
                    parser.error(f"No saved comparison runs found in {OUTPUT_DIR}")
                output_dir = folders[-1]
        else:
            output_dir = Path(args.plot_only)
            if not output_dir.is_absolute():
                output_dir = ROOT / output_dir
        print(f"Generating graphs from {output_dir}", flush=True)
        plot_saved_results(output_dir)
        return
    if not args.no_plots:
        try:
            import matplotlib
        except ImportError:
            parser.error("Install matplotlib with python -m pip install matplotlib, or use --no_plots")
    if args.epochs < 1 or args.rounds < 1 or args.ablation_hidden_size < 1:
        parser.error("epochs, rounds and hidden size must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")

    if args.mode == "optimized":
        experiments = OPTIMIZED
    else:
        shared = {"lr": args.ablation_lr, "hidden_size": args.ablation_hidden_size, "batch_size": 32}
        experiments = {
            "jaynet_triplet": {**JAYNET, **TRIPLET, **shared},
            "johnnet_contrastive": {**JOHNNET, **CONTRASTIVE, **shared},
            "jaynet_contrastive": {**JAYNET, **CONTRASTIVE, **shared},
            "johnnet_triplet": {**JOHNNET, **TRIPLET, **shared},
        }

    # Reuse a single results folder. Remove only files generated by this script
    # so results from different seeds or modes cannot be accidentally mixed.
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("jaynet_triplet", "johnnet_contrastive",
                 "jaynet_contrastive", "johnnet_triplet"):
        for path in output_dir.glob(f"{name}_seed*.json"):
            path.unlink()
    for filename in ("runs.csv", "per_benchmark.csv", "learning_curves.csv", "summary.csv"):
        (output_dir / filename).unlink(missing_ok=True)
    for filename in ("overall_metrics.png", "benchmark_test_ari.png",
                     "learning_mean_test_ari.png", "learning_mean_test_pair_auc.png",
                     "learning_mean_test_pairwise_f1.png", "runtime.png", "parameters.png"):
        (GRAPH_DIR / filename).unlink(missing_ok=True)

    runs, benchmarks, curves = [], [], []
    for name, config in experiments.items():
        for seed in args.seeds:
            run, benchmark_rows, curve_rows = run_experiment(name, config, seed, args, output_dir)
            runs.append(run)
            benchmarks.extend(benchmark_rows)
            curves.extend(curve_rows)
            # Save progress after each completed model/seed run.
            write_csv(output_dir / "runs.csv", runs)
            write_csv(output_dir / "per_benchmark.csv", benchmarks)
            write_csv(output_dir / "learning_curves.csv", curves)
            write_csv(output_dir / "summary.csv", summarize(runs))

    print("\nRanked by mean final test ARI:")
    for row in summarize(runs):
        print(f"{row['experiment']}: {row['mean_final_test_ari']:.4f}")
    print(f"Results saved to {output_dir}")
    if not args.no_plots:
        create_graphs(runs, benchmarks, curves)


if __name__ == "__main__":
    main()