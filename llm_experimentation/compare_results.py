"""Plot the LLM runs on one dataset (optionally against models run through experiments/run_benchmarks.py),
and write a summary table.

    # the charts in results/llm_experimentation/: benchmark 1 (red + blue), all LLM strategies, + one chart per strategy
    python llm_experimentation/compare_results.py --config color_red-blue --name benchmark1_red-blue_sonnet46 --per-strategy
    python llm_experimentation/compare_results.py --list              # show every run found

Outputs, in results/llm_experimentation/ (<name> = --name, default --config):
    <name>_strategy_comparison.png        every run on one chart (ARI on all items, and test ARI)
    <name>_summary.csv                    per run: start / final / best ARI and test ARI, test pair AUC, cost
    llm_strategy_charts/<name>_<strategy>.png   with --per-strategy: one chart per LLM strategy

Runs are found by their run_config.json anywhere under results/llm_experimentation/. --config picks the
dataset, named <column>_<categories joined by -|all>. --reference (optional) takes one or more
run_benchmarks.py JSON files; the per-round "history" of each one's --benchmark entry is drawn as well.
Colour = method (each LLM strategy, any reference model), line style = clustering (solid: fixed k; dotted:
HDBSCAN or the LLM picks the number of groups), marker = LLM strategy; x = feedback round.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS = REPO_ROOT / "results" / "llm_experimentation"   # every LLM run folder lives here

METHOD_COLORS = {"Triplet learning model": "#2a78d6", "Contrastive loss model": "#eb6834",    # combined chart
                 "schema": "#1baf7a", "open": "#eda100", "direct": "#e87ba4"}
STRATEGY_MARKERS = {"schema": "o", "open": "P", "direct": "X"}     # anything else (old runs): square
AUTO_COLOR, FIXED_K_COLOR = "#2a78d6", "#eb6834"    # per-strategy charts: HDBSCAN / LLM-chosen groups vs fixed k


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
    """<column>_<categories joined by ->, e.g. color_red-blue."""
    cats = cfg.get("categories") or ["all"]
    return f"{cfg['column']}_{'-'.join(cats)}"


def read_reference(path: Path, benchmark: str) -> dict:
    """One benchmark of a run_benchmarks.py JSON file: label, per-round rows, method and clusterer setting."""
    entry = json.loads(path.read_text(encoding="utf-8"))[benchmark]
    if "history" not in entry:
        raise SystemExit(f"{path} has no per-round history; rerun experiments/run_benchmarks.py to get one")
    model = {"triplet": "Triplet learning model", "contrastive": "Contrastive loss model"}.get(
        entry["test"]["model"], f"{entry['test']['model']} model")
    clusterer = entry["test"].get("clusterer", "hdbscan")         # files from before --clusterer used HDBSCAN
    if clusterer is None:                                         # run_benchmarks.py's default on benchmark1: k-means
        clusterer = "kmeans"
    setting = "HDBSCAN" if clusterer == "hdbscan" else f"k-means, k={entry['test'].get('k') or 'number of classes'}"
    return {"label": f"{model}, {setting}", "rows": entry["history"],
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
        if not (d / "history.csv").exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        strategy = cfg.get("strategy") or "schema"           # the earliest runs predate --strategy
        r = {"dir": d.name, "dataset": dataset_name(cfg), "model": cfg["model"], "arm": cfg["inputs"],
             "model_id": cfg.get("model_id", cfg["model"]), "seed": cfg.get("seed", "?"),
             "strategy": strategy, "dry_run": cfg.get("dry_run", False), "rows": read_history(d / "history.csv"),
             "clusters": cfg.get("clusters", "auto"), "k": len(cfg.get("categories") or []) or "k"}
        r["label"] = f"{strategy} strategy, {llm_setting(r)} ({d.name})"
        runs.append(r)
    return runs


def conditions(runs: list[dict]) -> str:
    """The settings the runs share, for chart titles, e.g. 'image inputs, <model id>, seed 0, 20 rounds'
    (a setting that differs between runs is listed as 'a / b')."""
    def values(key):
        """The distinct values of `key` across the runs, joined by ' / '."""
        return " / ".join(str(v) for v in dict.fromkeys(r[key] for r in runs))
    rounds = " / ".join(str(n) for n in dict.fromkeys(len(r["rows"]) - 1 for r in runs))
    return f"{values('arm')} inputs, {values('model_id')}, seed {values('seed')}, {rounds} rounds"


def plot_per_strategy(runs: list[dict], name: str, plt):
    """One chart per LLM strategy: ARI and test ARI, auto clustering vs a fixed k."""
    groups: dict[str, list] = {}
    for r in runs:
        groups.setdefault(r["strategy"], []).append(r)
    out_dir = RESULTS / "llm_strategy_charts"
    out_dir.mkdir(exist_ok=True)
    for strategy, lines in groups.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, metric, title in zip(axes, ("ari", "test_ari"), ("ARI (all items)", "Test ARI (held-out 20%)")):
            for run in sorted(lines, key=lambda run: run["clusters"] != "k"):    # fixed k first, then auto
                rows, fixed_k = run["rows"], run["clusters"] == "k"
                ax.plot([as_float(r["round"]) for r in rows], [as_float(r[metric]) for r in rows], label=llm_setting(run),
                        color=FIXED_K_COLOR if fixed_k else AUTO_COLOR, lw=2, marker="o", ms=4)
            ax.set(title=title, xlabel="Feedback round", ylim=(-0.1, 1.05))
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Adjusted Rand Index")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        fig.suptitle(f"LLM {strategy} strategy, {name}\n{conditions(lines)}", fontsize=11)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        path = out_dir / f"{name}_{strategy}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


def main(argv=None):
    """Find the runs for --config, draw the comparison chart (+ per-strategy charts) and write the summary csv."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="color_red-blue", help="dataset to plot, e.g. color_red-blue (see --list)")
    p.add_argument("--reference", type=Path, nargs="+", default=[], help="run_benchmarks.py JSON files to draw as references")
    p.add_argument("--benchmark", default="benchmark1", help="which entry of each --reference (benchmark1 = image, red + blue)")
    p.add_argument("--include-dry-runs", action="store_true", help="also plot fake-LLM dry runs")
    p.add_argument("--list", action="store_true", help="print every run found and exit")
    p.add_argument("--name", default=None, help="prefix of the output files (default: --config), "
                                                "e.g. benchmark1_red-blue_sonnet46")
    p.add_argument("--per-strategy", action="store_true",
                   help="also draw one chart per LLM strategy in llm_strategy_charts/")
    args = p.parse_args(argv)
    name = args.name or args.config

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
                                                  "marker": STRATEGY_MARKERS.get(r["strategy"], "s"), "ms": 5})
               for r in runs]
    if not series:
        raise SystemExit(f"nothing to plot for {args.config} (try --list)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric, title in zip(axes, ("ari", "test_ari"), ("ARI (all items)", "Test ARI (held-out 20%)")):
        for label, rows, style in series:
            ax.plot([as_float(r["round"]) for r in rows], [as_float(r[metric]) for r in rows], label=label, **style)
        ax.set(title=title, xlabel="Feedback round")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Adjusted Rand Index")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8, handlelength=5)   # long enough to show the dashes
    title = f"LLM strategies{' vs. reference models' if refs else ''}, {name}"
    fig.suptitle(title + (f"\n{conditions(runs)}" if runs else ""), fontsize=11)
    fig.tight_layout(rect=(0, 0.05 + 0.03 * (len(labels) // 2), 1, 0.95))
    out_png = RESULTS / f"{name}_strategy_comparison.png"
    fig.savefig(out_png, dpi=150)
    if args.per_strategy:
        plot_per_strategy(runs, name, plt)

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
    out_csv = RESULTS / f"{name}_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"Saved {out_png} and {out_csv}")


if __name__ == "__main__":
    main()
