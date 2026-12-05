"""Run JayNet repeatedly and generate per-benchmark plots and slide scores."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / 'experiments' / 'run_benchmarks.py'
OUTPUT = ROOT / 'results' / 'triplet_runs'
CONFIG = {
    'model': 'triplet', 'eval': 'triplet', 'lr': 0.003,
    'epochs': 10, 'hidden_size': 128, 'scaling_factor': 0.05,
    'batch_size': 32, 'preservation_weight': 0.5, 'margin': 0.2,
    'triplets_per_round': 64,
}
BENCHMARKS = {
    'benchmark1': 'Red–blue: image vectors',
    'benchmark2': 'Red–blue: text vectors',
    'benchmark3': 'Red–blue: mixed image/text vectors',
}
BENCHMARK6 = {'benchmark6': 'Red–blue–brown–green: image vectors'}
METRICS = {'test_f1': 'Test F1', 'test_ari': 'Test ARI',
           'test_pairwise_f1': 'Test pairwise F1'}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_run(path, rounds, benchmarks=BENCHMARKS):
    data = json.loads(path.read_text(encoding='utf-8'))
    for key in benchmarks:
        history = data[key]['history']
        if [r['round'] for r in history] != list(range(1, rounds + 1)):
            raise ValueError(f'{path}: {key} does not have {rounds} complete rounds')
        for row in history:
            for metric in METRICS:
                if not math.isfinite(row[metric]):
                    raise ValueError(f'{path}: nonfinite {metric} in {key}, round {row["round"]}')
    return data


def make_outputs(runs, output, benchmarks=BENCHMARKS, report_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    report_dir = report_dir or output
    report_dir.mkdir(parents=True, exist_ok=True)
    graph_dir = output / 'graphs'
    graph_dir.mkdir(parents=True, exist_ok=True)
    run_rows, summary_rows, history_rows = [], [], []
    for key, title in benchmarks.items():
        for seed, data in runs.items():
            history = data[key]['history']
            for row in history:
                history_rows.append({'benchmark': key, 'seed': seed, 'round': row['round'],
                                     **{m: row[m] for m in METRICS}})
        for metric, label in METRICS.items():
            fig, ax = plt.subplots(figsize=(6.4, 4.2), layout='constrained')
            peaks, finals = [], []
            for i, (seed, data) in enumerate(runs.items(), 1):
                history = data[key]['history']
                rounds = [r['round'] for r in history]
                scores = [r[metric] for r in history]
                peak = max(scores)
                peaks.append(peak)
                finals.append(scores[-1])
                run_rows.append({'benchmark': key, 'metric': metric, 'run': i,
                                 'seed': seed, 'peak_score': peak,
                                 'peak_round': rounds[scores.index(peak)],
                                 'final_score': scores[-1],
                                 'mean_across_rounds': mean(scores)})
                ax.plot(rounds, scores, marker='o', markersize=3.5,
                        linewidth=1.3, label=f'run {i}')
            ax.set_title(f'{metric} for {key.replace("benchmark", "benchmark ")}')
            ax.set_xlabel('Feedback rounds')
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            ax.legend(loc='best', fontsize=8)
            ax.set_xlim(1, max(2, rounds[-1]))
            if rounds[-1] <= 20:
                ax.set_xticks(range(1, rounds[-1] + 1, 2))
                # Include the last round even if it is even.
                if rounds[-1] % 2 == 0:
                    ax.set_xticks([*range(1, rounds[-1] + 1, 2), rounds[-1]])
            fig.savefig(graph_dir / f'{key}_{metric}.png', dpi=250)
            plt.close(fig)
            peak_max = max(peaks)
            final_max = max(finals)
            summary_rows.append({
                'benchmark': key, 'description': title, 'metric': metric,
                'num_runs': len(runs), 'mean_peak': mean(peaks),
                'std_peak': stdev(peaks) if len(peaks) > 1 else '',
                'max_peak': peak_max,
                'runs_at_max_peak': sum(math.isclose(p, peak_max, abs_tol=1e-9, rel_tol=0) for p in peaks),
                'mean_final': mean(finals),
                'std_final': stdev(finals) if len(finals) > 1 else '',
                'max_final': final_max,
                'runs_at_max_final': sum(math.isclose(p, final_max, abs_tol=1e-9, rel_tol=0) for p in finals),
            })
    write_csv(report_dir / 'summary.csv', summary_rows)
    write_csv(report_dir / 'per_run_scores.csv', run_rows)
    write_csv(report_dir / 'history.csv', history_rows)
    lines = ['JayNet — slide scores', f'{len(runs)} runs; seeds: {", ".join(map(str, runs))}',
             'Peak = maximum of the metric over rounds, calculated independently for each metric.',
             'The mean peak averages those maxima across runs; final uses only the last round.', '']
    for key, title in benchmarks.items():
        lines.extend([title, 'Peak-based scores:'])
        for metric in ('test_f1', 'test_ari'):
            row = next(r for r in summary_rows if r['benchmark'] == key and r['metric'] == metric)
            lines.append(f'Avg {METRICS[metric]}: {row["mean_peak"]:.3f}')
        for metric in ('test_f1', 'test_ari'):
            row = next(r for r in summary_rows if r['benchmark'] == key and r['metric'] == metric)
            lines.append(f'Max {METRICS[metric]}: {row["max_peak"]:.3f} (x{row["runs_at_max_peak"]})')
        lines.append('Final-round averages:')
        for metric in ('test_f1', 'test_ari', 'test_pairwise_f1'):
            row = next(r for r in summary_rows if r['benchmark'] == key and r['metric'] == metric)
            lines.append(f'Avg {METRICS[metric]}: {row["mean_final"]:.3f}')
        lines.append('')
    report = '\n'.join(lines)
    (report_dir / 'slide_scores.txt').write_text(report, encoding='utf-8')
    print('\n' + report)
    print(f'Graphs and scores saved to {output}')


# The repository's PCA viewer supplies the 3D projection and interactive HTML.
PCA_MODULE = ROOT / 'visualization' / 'visualize_embeddings_using_pca.py'
PCA_SPECS = {
    'benchmark1': ('image_vector', 'Image vectors'),
    'benchmark2': ('text_vector', 'Text vectors'),
    'benchmark3': ('image_vector+text_vector', 'Mixed image/text vectors'),
}


def make_pca_outputs(output, seed, benchmark6_only=False, include6=None):
    import importlib.util
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    spec = importlib.util.spec_from_file_location('hgde_pca_viewer', PCA_MODULE)
    if spec is None or spec.loader is None or not PCA_MODULE.is_file():
        raise FileNotFoundError(f'Cannot find repository PCA viewer: {PCA_MODULE}')
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    source = output / 'visualizations' / f'seed{seed}'
    dest = output / 'graphs' / 'pca' / f'seed{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    prepared = []
    specs = {} if benchmark6_only else dict(PCA_SPECS)
    if benchmark6_only or include6 is not False:
        specs['benchmark6'] = ('image_vector', 'Four-color image vectors')
    for key, (vector, title) in specs.items():
        wanted = {'red', 'blue', 'brown', 'green'} if key == 'benchmark6' else {'red', 'blue'}
        # Find bundles by manifest metadata, not by assumed directory names.
        matches = []
        for manifest_path in source.rglob('visualization.json'):
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if (manifest.get('embedding_column') == vector and
                    manifest.get('label_column') == 'color'):
                folder = manifest_path.parent
                df = pd.read_csv(folder / 'assignments.csv')
                if set(df['true_label'].astype(str).str.lower()) == wanted:
                    matches.append((folder, df, manifest))
        if not matches and key == 'benchmark6' and not benchmark6_only and include6 is None:
            continue
        if len(matches) != 1:
            extra = ' --benchmark6_only' if key == 'benchmark6' else ''
            raise ValueError(f'{key}: expected one {sorted(wanted)} bundle in {source}, found {len(matches)}. '
                             f'Run with --pca_replay --pca_seed {seed}{extra}')
        folder, df, manifest = matches[0]
        baseline = np.load(folder / 'baseline_embeddings.npy', allow_pickle=False)
        transformed = np.load(folder / 'transformed_embeddings.npy', allow_pickle=False)
        if baseline.ndim != 2 or transformed.shape != baseline.shape or len(df) != len(baseline):
            raise ValueError(f'Mismatched embedding shapes/assignments: {folder}')
        if 'row_index' in df and not np.array_equal(df['row_index'].to_numpy(), np.arange(len(df))):
            raise ValueError(f'Incorrect row alignment: {folder}')
        labels = df['true_label'].astype(str).to_numpy()
        settings = manifest.get('run_settings', {})
        if settings.get('seed', seed) != seed:
            raise ValueError(f'Wrong seed in {folder}')
        views = []
        for name, values, cluster_col in [('Baseline', baseline, 'cluster_before'),
                                           ('Transformed', transformed, 'cluster_after')]:
            # Match the repository viewer: fit a separate 3-component PCA to each state.
            pca = viewer.PCA(n_components=3, random_state=0)
            coordinates = pca.fit_transform(values)
            view = viewer.build_view(name, coordinates, labels,
                                     df[cluster_col].astype(str).to_numpy(), pca.explained_variance_ratio_)
            if 'name' in df:
                for point, item_name in zip(view['points'], df['name']):
                    point['name'] = str(item_name)
            views.append(view)
        viewer.write_page(dest / f'{key}_interactive.html', f'{title} — JayNet seed {seed}', views)
        prepared.append((key, title, views, settings.get('rounds')))

    # Reproduce the original interactive viewer's dark, orthographic 3D scatter style.
    def draw(ax, view):
        xyz = np.array([point['xyz'] for point in view['points']])
        labels = [point['label'].lower() for point in view['points']]
        bounds = np.array(view['bounds'])
        center = bounds.mean(axis=1)
        span = max((bounds[:, 1] - bounds[:, 0]).max(), 1e-12)
        yaw, pitch = -.72, .48
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        def project(values):
            x, y, z = ((np.asarray(values) - center) / span).T
            rx, ry = x * cy - y * sy, x * sy + y * cy
            return np.column_stack((rx, ry * cp - z * sp, ry * sp + z * cp))
        ax.set_facecolor('#111318')
        for i in range(3):
            edge = np.zeros(3)
            edge[i] = span * .55
            a, b = project([center-edge, center+edge])
            ax.plot([a[0], b[0]], [a[1], b[1]], color='#59616c', linewidth=.65, zorder=1)
            ax.annotate(f'PC{i+1} ({view["variance"][i]:.1f}%)', b[:2],
                        xytext=(3, 3), textcoords='offset points', color='#aab1bd', fontsize=7)
        projected = project(xyz)
        order = np.argsort(projected[:, 2])
        # Same red/blue palette as the repo's interactive view (red is muted brown).
        # Keep the existing two-color palette; use a distinct red in four-color plots.
        palette = dict(viewer.SEMANTIC_COLORS)
        palette['red'] = viewer.PALETTE[3] if 'brown' in labels else viewer.PALETTE[1]
        colors = [palette.get(labels[i], viewer.PALETTE[0]) for i in order]
        ax.scatter(projected[order, 0], projected[order, 1], c=colors, s=12,
                   alpha=.84, linewidths=0, zorder=2)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(-.82, .82)
        ax.set_ylim(-.72, .72)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Generate the extra pair separately so the existing three-column grid is unchanged.
    from matplotlib.lines import Line2D
    for key, title, views, rounds in prepared:
        if key != 'benchmark6':
            continue
        pair, pair_axes = plt.subplots(2, 1, figsize=(4.8, 7.4), facecolor='#111318', layout='constrained')
        for row, view in enumerate(views):
            stage = 'before' if row == 0 else 'after'
            draw(pair_axes[row], view)
            pair_axes[row].set_title('Before training' if row == 0 else f'After round {rounds}' if rounds is not None else 'After training', color='#e7e9ee')
            single, ax = plt.subplots(figsize=(4.4, 3.5), facecolor='#111318')
            draw(ax, view)
            single.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
            single.savefig(dest / f'{key}_{stage}.png', dpi=250, facecolor=single.get_facecolor())
            plt.close(single)
        palette = {**viewer.SEMANTIC_COLORS, 'red': viewer.PALETTE[3]}
        pair.legend(handles=[Line2D([], [], marker='o', linestyle='', color=palette[label], label=label.title()) for label in ('red','blue','brown','green')], loc='lower center', ncol=4, frameon=False, labelcolor='#e7e9ee', fontsize=8)
        pair.suptitle(f'JayNet — seed {seed} | Four-color image PCA', color='#e7e9ee', fontsize=11)
        pair.get_layout_engine().set(rect=(0,.045,1,.95))
        pair.savefig(dest / 'benchmark6_pca_pair.png', dpi=250, facecolor=pair.get_facecolor())
        plt.close(pair)
    prepared = [item for item in prepared if item[0] != 'benchmark6']
    if not prepared:
        print(f'PCA graphs and interactive pages saved to {dest}')
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), facecolor='#111318', layout='constrained')
    for col, (key, title, views, rounds) in enumerate(prepared):
        for row, view in enumerate(views):
            draw(axes[row, col], view)
            stage = 'Before training' if row == 0 else f'After round {rounds}' if rounds is not None else 'After training'
            axes[row, col].set_title(f'{title} — {stage}', color='#e7e9ee', fontsize=11)
            single, ax = plt.subplots(figsize=(4.4, 3.5), facecolor='#111318')
            draw(ax, view)
            single.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
            single.savefig(dest / f'{key}_{"before" if row == 0 else "after"}.png', dpi=250,
                           facecolor=single.get_facecolor())
            plt.close(single)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color=viewer.SEMANTIC_COLORS['blue'], label='Blue (true label)'),
                        Line2D([], [], marker='o', linestyle='', color=viewer.PALETTE[1], label='Red (true label)')],
               loc='lower center', bbox_to_anchor=(.5, -.005), ncol=2, frameon=False, labelcolor='#e7e9ee')
    fig.suptitle(f'JayNet — seed {seed} | 3D PCA before and after feedback', color='#e7e9ee', fontsize=15)
    fig.get_layout_engine().set(rect=(0, .055, 1, .945))
    fig.savefig(dest / 'pca_slide_grid.png', dpi=250, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f'PCA graphs and interactive pages saved to {dest}')


def run_pca_replay(output, seed, rounds, verbose=False):
    # Replay a single seed to recover missing embeddings without overwriting the five-run scores.
    command = [sys.executable, str(RUNNER), '--rounds', str(rounds), '--seed', str(seed),
               '--simple', '--save_file', str(output / 'visualizations' / f'seed{seed}_replay.json'),
               '--visualization_dir', str(output / 'visualizations' / f'seed{seed}')]
    for name, value in CONFIG.items():
        command.extend([f'--{name}', str(value)])
    if verbose:
        command.append('--verbose')
    subprocess.run(command, cwd=ROOT, check=True)


def run_benchmark6(output, seed, rounds, verbose=False, save_embeddings=True, replay=False):
    """Run only the existing benchmark 6 function, without changing run_benchmarks.py."""
    report = output / 'benchmark6'
    report.mkdir(parents=True, exist_ok=True)
    path = report / (f'jaynet_seed{seed}_replay.json' if replay else f'jaynet_seed{seed}.json')
    settings = {**CONFIG, 'seed': seed, 'rounds': rounds, 'verbose': verbose,
                'clusterer': None, 'k': None, 'dropout': .1, 'l1_reg': .0001,
                'simple': False, 'benchmark1_only': False, 'save_file': str(path),
                'visualization_dir': str(output / 'visualizations' / f'seed{seed}') if save_embeddings else None}
    code = """
import argparse, json, sys
from pathlib import Path
from experiments import run_benchmarks as runner
args = argparse.Namespace(**json.loads(sys.argv[1]))
metrics, best, iteration, history = runner.pokemon_color_benchmark(
    args, args.rounds, ['red', 'blue', 'green', 'brown'], 'image_vector')
result = {'benchmark6': {'test': vars(args), 'description': 'runs image vector clustering by red, blue, green, and brown pokemon',
          'final_metrics': metrics, 'best_metrics': best, 'best_iteration': iteration, 'history': history}}
Path(args.save_file).write_text(json.dumps(result, default=str), encoding='utf-8')
"""
    print(f'Running benchmark 6, seed {seed}', flush=True)
    subprocess.run([sys.executable, '-c', code, json.dumps(settings)], cwd=ROOT, check=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--simple', action='store_true', help='Run only the first five benchmarks (default: all 15)')
    parser.add_argument('--benchmark6_only', action='store_true', help='Run or plot only benchmark 6; keep original results intact')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--plot_only', action='store_true', help='Read existing seed JSON files without retraining')
    parser.add_argument('--output_dir', type=Path, default=OUTPUT)
    pca_mode = parser.add_mutually_exclusive_group()
    pca_mode.add_argument('--pca_only', action='store_true', help='Plot PCA from saved embeddings without training')
    pca_mode.add_argument('--pca_replay', action='store_true', help='Rerun one selected seed on the first five benchmarks to recover embeddings')
    pca_mode.add_argument('--no_pca', action='store_true', help='Skip embedding export and PCA plots')
    parser.add_argument('--pca_seed', type=int, default=None, help='Seed to visualize (default: first requested seed)')
    args = parser.parse_args()
    if args.simple and args.benchmark6_only:
        parser.error('--simple excludes benchmark 6; use --benchmark6_only by itself')
    if args.rounds < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Rounds must be positive and seeds must be unique')
    # Fail early if plotting is unavailable.
    import matplotlib  # noqa: F401
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pca_seed = args.pca_seed if args.pca_seed is not None else args.seeds[0]
    if args.pca_only or args.pca_replay:
        if args.plot_only:
            parser.error('--plot_only cannot be combined with PCA-only/replay modes')
        if args.pca_replay:
            if args.benchmark6_only:
                run_benchmark6(output, pca_seed, args.rounds, args.verbose, replay=True)
            else:
                run_pca_replay(output, pca_seed, args.rounds, args.verbose)
        make_pca_outputs(output, pca_seed, benchmark6_only=args.benchmark6_only, include6=False if args.pca_replay and not args.benchmark6_only else None)
        return
    if not args.no_pca and not args.plot_only and pca_seed not in args.seeds:
        parser.error('--pca_seed must be among --seeds when training')
    runs = {}
    if args.benchmark6_only:
        for seed in args.seeds:
            if args.plot_only:
                path = output / 'benchmark6' / f'jaynet_seed{seed}.json'
                if not path.exists():
                    path = output / f'jaynet_seed{seed}.json'
            else:
                path = run_benchmark6(output, seed, args.rounds, args.verbose, not args.no_pca)
            runs[seed] = load_run(path, args.rounds, BENCHMARK6)
        make_outputs(runs, output, BENCHMARK6, output / 'benchmark6')
        if not args.no_pca and not args.plot_only:
            make_pca_outputs(output, pca_seed, benchmark6_only=True)
        return
    for seed in args.seeds:
        path = output / f'jaynet_seed{seed}.json'
        if not args.plot_only:
            command = [sys.executable, str(RUNNER),
                       '--rounds', str(args.rounds), '--seed', str(seed), '--save_file', str(path)]
            if not args.no_pca:
                command.extend(['--visualization_dir', str(output / 'visualizations' / f'seed{seed}')])
            # Match John's benchmark-default clustering algorithm.
            if args.simple:
                command.append('--simple')
            for name, value in CONFIG.items():
                command.extend([f'--{name}', str(value)])
            if args.verbose:
                command.append('--verbose')
            print(f'Running JayNet with seed {seed}', flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        runs[seed] = load_run(path, args.rounds)
        if not args.plot_only:
            expected = {f'benchmark{i}' for i in range(1, 6 if args.simple else 16)}
            if set(runs[seed]) != expected:
                raise ValueError(f'{path}: incomplete benchmark suite')
    has6 = ['benchmark6' in data for data in runs.values()]
    if any(has6) and not all(has6):
        raise ValueError('Benchmark 6 is missing from some seeds. Use --benchmark6_only to run it for every seed.')
    selected = {**BENCHMARKS, **BENCHMARK6} if all(has6) else BENCHMARKS
    if all(has6):
        for seed in args.seeds:
            load_run(output / f'jaynet_seed{seed}.json', args.rounds, BENCHMARK6)
    make_outputs(runs, output, selected)
    if not args.no_pca and not args.plot_only:
        make_pca_outputs(output, pca_seed, include6=all(has6))


if __name__ == '__main__':
    main()