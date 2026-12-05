"""Plot LLM runs against a model run through experiments/run_benchmarks.py, and write a summary table.

    python llm_experimentation/compare_results.py                    # red + blue runs (color_red-blue)
<<<<<<< HEAD
    python llm_experimentation/compare_results.py --reference results/benchmark_results/jay_history.json
        results/benchmark_results/john_history.json                  # with Jay's and John's models
    python llm_experimentation/compare_results.py --list              # show every run found

Runs are found by their run_config.json anywhere under results/llm_experimentation/ (except
results/llm_experimentation/archive/). --config picks the dataset, named <column>_<categories joined by -|all>
(runs from before the switch to src/utils keep their old names, e.g. color_3c_all). --reference takes one
or more run_benchmarks.py JSON files; the per-round "history" of each one's --benchmark entry is drawn.
Colour = model, line style = input arm, marker = strategy; x = feedback round.
=======
    python llm_experimentation/compare_results.py --per-method --reference results/benchmark_results/jay_kmeans.json
        results/benchmark_results/john_kmeans.json                   # with the triplet learning and contrastive loss models, + one chart per method
    python llm_experimentation/compare_results.py --list              # show every run found

Runs are found by their run_config.json anywhere under results/llm_experimentation/. --config picks the
dataset, named <column>_<categories joined by -|all>. --reference takes one
or more run_benchmarks.py JSON files; the per-round "history" of each one's --benchmark entry is drawn.
Colour = method (triplet learning, contrastive loss, each LLM strategy), line style = clustering (solid: fixed k; dotted: HDBSCAN or
the LLM picks the number of groups), marker = LLM strategy; x = feedback round.
>>>>>>> main
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = REPO_ROOT / "results" / "llm_experimentation"   # every LLM run folder lives here

<<<<<<< HEAD
MODEL_COLORS = {"sonnet": "#2a78d6", "terra": "#eb6834", "opus": "#1baf7a", "fake": "#6250d6"}
ARM_STYLES = {"image": "-", "image+text": "--", "text": ":"}
=======
METHOD_COLORS = {"Triplet learning model": "#2a78d6", "Contrastive loss model": "#eb6834",    # combined chart
                 "schema": "#1baf7a", "open": "#eda100", "direct": "#e87ba4"}
>>>>>>> main
STRATEGY_MARKERS = {"schema": "o", "open": "P", "direct": "X"}     # anything else (old runs): square
AUTO_COLOR, FIXED_K_COLOR = "#2a78d6", "#eb6834"    # per-method charts: HDBSCAN / LLM-chosen groups vs fixed k


def read_history(path: Path) -> list[dict]:
    """The rows of a run's history.csv, as dicts of strings."""
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(v):
    """v as a float, or NaN when it is blank or not a number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def dataset_name(cfg: dict) -> str:
<<<<<<< HEAD
    """<column>_<categories joined by ->, or the old <column>_<N>c_<all|sample size> for runs from before."""
    if "top_labels" in cfg:
        top = f"{cfg['top_labels']}c" if cfg["top_labels"] else "allc"
        return f"{cfg['column']}_{top}_{cfg.get('sample_size') or 'all'}"
=======
    """<column>_<categories joined by ->, e.g. color_red-blue."""
>>>>>>> main
    cats = cfg.get("categories") or ["all"]
    return f"{cfg['column']}_{'-'.join(cats)}"


def read_reference(path: Path, benchmark: str) -> dict:
    """One benchmark of a run_benchmarks.py JSON file: label, per-round rows, method and clusterer setting."""
    entry = json.loads(path.read_text(encoding="utf-8"))[benchmark]
    if "history" not in entry:
        raise SystemExit(f"{path} has no per-round history; rerun experiments/run_benchmarks.py to get one")
<<<<<<< HEAD
    model = {"triplet": "Jay's triplet model", "contrastive": "John's contrastive model"}.get(
=======
    model = {"triplet": "Triplet learning model", "contrastive": "Contrastive loss model"}.get(
>>>>>>> main
        entry["test"]["model"], f"{entry['test']['model']} model")
    clusterer = entry["test"].get("clusterer", "hdbscan")         # files from before --clusterer used HDBSCAN
    if clusterer is None:                                         # run_benchmarks.py's default on benchmark1: k-means
        clusterer = "kmeans"
    setting = "HDBSCAN" if clusterer == "hdbscan" else f"k-means, k={entry['test'].get('k') or 'number of classes'}"
<<<<<<< HEAD
    return {"label": f"{model}, {setting} ({benchmark}: {entry['description']})", "rows": entry["history"],
=======
    return {"label": f"{model}, {setting}", "rows": entry["history"],
>>>>>>> main
            "method": model, "setting": setting, "fixed_k": clusterer != "hdbscan"}


def llm_setting(r: dict) -> str:
    """How an LLM run clustered: HDBSCAN / k-means for schema and open, the LLM's own groups for direct."""
    if r["strategy"] == "direct":
        return f"exactly {r['k']} groups" if r["clusters"] == "k" else "LLM picks the number of groups"
    return f"k-means, k={r['k']}" if r["clusters"] == "k" else "HDBSCAN"


def find_runs() -> list[dict]:
    """Every results folder with run_config.json + history.csv."""
    runs = []
    for cfg_path in sorted(RESULTS.rglob("run_config.json")):
        d = cfg_path.parent
        if not (d / "history.csv").exists() or "archive" in d.parts:
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        strategy = cfg.get("strategy") or "schema"           # the earliest runs predate --strategy
<<<<<<< HEAD
        model_id = (cfg.get("model_id") or cfg["model"]).split(".")[-1]
        runs.append({"dir": d.name, "dataset": dataset_name(cfg), "model": cfg["model"], "arm": cfg["inputs"],
                     "strategy": strategy, "dry_run": cfg.get("dry_run", False), "rows": read_history(d / "history.csv"),
                     "clusters": cfg.get("clusters", "auto"), "k": len(cfg.get("categories") or []) or "k",
                     "label": f"{model_id} / {cfg['inputs']} / {strategy} ({d.name})"})
=======
        r = {"dir": d.name, "dataset": dataset_name(cfg), "model": cfg["model"], "arm": cfg["inputs"],
             "strategy": strategy, "dry_run": cfg.get("dry_run", False), "rows": read_history(d / "history.csv"),
             "clusters": cfg.get("clusters", "auto"), "k": len(cfg.get("categories") or []) or "k"}
        r["label"] = f"{strategy} strategy, {llm_setting(r)} ({d.name})"
        runs.append(r)
>>>>>>> main
    return runs


def plot_per_method(refs: list[dict], runs: list[dict], config: str, plt):
<<<<<<< HEAD
    """One chart per method (Jay, John, each LLM strategy): ARI and test ARI, auto clustering vs a fixed k."""
=======
    """One chart per method (triplet learning, contrastive loss, each LLM strategy): ARI and test ARI, auto
    clustering vs a fixed k."""
>>>>>>> main
    groups: dict[str, list] = {}
    for ref in refs:
        groups.setdefault(ref["method"], []).append((ref["setting"], ref["fixed_k"], ref["rows"]))
    for r in runs:
        groups.setdefault(f"LLM, {r['strategy']} strategy", []).append((llm_setting(r), r["clusters"] == "k", r["rows"]))
    out_dir = RESULTS / "per_method"
    out_dir.mkdir(exist_ok=True)
    for method, lines in groups.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, metric, title in zip(axes, ("ari", "test_ari"), ("ARI (all items)", "Test ARI (held-out 20%)")):
<<<<<<< HEAD
            for setting, fixed_k, rows in sorted(lines, key=lambda line: line[1]):    # auto first, then fixed k
=======
            for setting, fixed_k, rows in sorted(lines, key=lambda line: not line[1]):    # fixed k first, then auto
>>>>>>> main
                ax.plot([as_float(r["round"]) for r in rows], [as_float(r[metric]) for r in rows], label=setting,
                        color=FIXED_K_COLOR if fixed_k else AUTO_COLOR, lw=2, marker="o", ms=4)
            ax.set(title=title, xlabel="Feedback round", ylim=(-0.1, 1.05))
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Adjusted Rand Index")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        fig.suptitle(f"{method}: {config}")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        path = out_dir / f"{method.replace(chr(39), '').replace(',', '').replace(' ', '_')}_{config}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def main(argv=None):
<<<<<<< HEAD
=======
    """Find the runs for --config, draw the comparison chart (+ per-method charts) and write the summary csv."""
>>>>>>> main
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="color_red-blue", help="dataset to plot, e.g. color_red-blue (see --list)")
    p.add_argument("--reference", type=Path, nargs="+", default=[], help="run_benchmarks.py JSON files to draw as references")
    p.add_argument("--benchmark", default="benchmark1", help="which entry of each --reference (benchmark1 = image, red + blue)")
    p.add_argument("--include-dry-runs", action="store_true", help="also plot fake-LLM dry runs")
    p.add_argument("--list", action="store_true", help="print every run found and exit")
    p.add_argument("--per-method", action="store_true",
                   help="also draw one chart per method (each reference model, each LLM strategy) in per_method/")
    args = p.parse_args(argv)

    all_runs = find_runs()
    if args.list:
        for r in sorted(all_runs, key=lambda r: r["dataset"]):
            print(f"{r['dataset']:<16} {r['label']}  rounds={len(r['rows']) - 1}" + ("  [dry run]" if r["dry_run"] else ""))
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in all_runs if r["dataset"] == args.config and (args.include_dry_runs or not r["dry_run"])]
    refs = [read_reference(path, args.benchmark) for path in args.reference]
<<<<<<< HEAD
    series = []
    for ref, ls in zip(refs, ["-", "--", ":", "-."]):                   # references: thick dark lines
        series.append((ref["label"], ref["rows"], {"color": "#3d3d3a", "lw": 2.5, "ls": ls}))
    series += [(f"LLM {r['label']}", r["rows"], {"color": MODEL_COLORS.get(r["model"], "#e87ba4"), "lw": 2,
                                                  "ls": ARM_STYLES.get(r["arm"], "-"),
=======
    # each method's pair in a row: fixed k first (solid line), then HDBSCAN / LLM-chosen groups (dotted)
    method_order = {m: i for i, m in enumerate(dict.fromkeys(ref["method"] for ref in refs))}
    refs = sorted(refs, key=lambda ref: (method_order[ref["method"]], not ref["fixed_k"]))
    runs = sorted(runs, key=lambda r: (r["strategy"], r["clusters"] != "k"))
    series = []
    for ref in refs:                                                    # references: thicker, no markers
        series.append((ref["label"], ref["rows"], {"color": METHOD_COLORS.get(ref["method"], "#6250d6"), "lw": 2.5,
                                                   "ls": "-" if ref["fixed_k"] else ":"}))
    series += [(f"LLM {r['label']}", r["rows"], {"color": METHOD_COLORS.get(r["strategy"], "#6250d6"), "lw": 2,
                                                  "ls": "-" if r["clusters"] == "k" else ":",
>>>>>>> main
                                                  "marker": STRATEGY_MARKERS.get(r["strategy"], "s"), "ms": 5})
               for r in runs]
    if not series:
        raise SystemExit(f"nothing to plot for {args.config} (try --list)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric, title in zip(axes, ("ari", "test_ari"), ("ARI (all items)", "Test ARI (held-out 20%)")):
        for label, rows, style in series:
            ax.plot([as_float(r["round"]) for r in rows], [as_float(r[metric]) for r in rows], label=label, **style)
        ax.set(title=title, xlabel="Feedback round")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Adjusted Rand Index")
    handles, labels = axes[0].get_legend_handles_labels()
<<<<<<< HEAD
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
=======
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8, handlelength=5)   # long enough to show the dashes
>>>>>>> main
    fig.suptitle(f"LLM baselines vs. reference model: {args.config}")
    fig.tight_layout(rect=(0, 0.05 + 0.03 * (len(labels) // 2), 1, 0.95))
    out_png = RESULTS / f"comparison_{args.config}.png"
    fig.savefig(out_png, dpi=150)
    if args.per_method:
        plot_per_method(refs, runs, args.config, plt)

    summary = []
    for label, rows, _ in series:
        rounds = [int(as_float(r["round"])) for r in rows]
        ari, test = [as_float(r["ari"]) for r in rows], [as_float(r["test_ari"]) for r in rows]
        best = max(range(len(test)), key=lambda i: test[i])
        summary.append({"series": label, "rounds": rounds[-1], "ari_start": ari[0], "ari_final": ari[-1],
                        "test_ari_start": test[0], "test_ari_final": test[-1], "test_ari_best": test[best],
                        "test_ari_best_round": rounds[best],
                        "first_round_ari_0.95": next((n for n, a in zip(rounds, ari) if a >= 0.95), ""),
                        "test_pair_auc_final": as_float(rows[-1].get("test_pair_auc")),
                        "usd_total": rows[-1].get("usd_total", "")})
        print(f"{label:<60} ARI {ari[0]:.3f} -> {ari[-1]:.3f} | test ARI {test[0]:.3f} -> {test[-1]:.3f}")
    out_csv = RESULTS / f"summary_{args.config}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"Saved {out_png} and {out_csv}")


if __name__ == "__main__":
    main()
