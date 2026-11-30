# Demo for presentation
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def cluster_names(benchmark, predictions):
    """Align arbitrary cluster IDs with class names using feedback-pool labels only.
    This is for displaying results, not training or assigning clusters.
    """
    classes = np.unique(benchmark.true_labels)
    clusters = np.unique(predictions)
    pool = ~benchmark.test_mask
    counts = np.array([
        [np.count_nonzero(pool & (predictions == k) & (benchmark.true_labels == c))
         for c in classes] for k in clusters
    ])
    rows, cols = linear_sum_assignment(-counts)
    return {int(clusters[r]): str(classes[c]) for r, c in zip(rows, cols)}


def distances(vectors, triplet, margin):
    a, p, n = triplet
    ap = float(np.linalg.norm(vectors[a] - vectors[p]))
    an = float(np.linalg.norm(vectors[a] - vectors[n]))
    return {"ap": ap, "an": an, "gap": an - ap,
            "triplet_loss": max(0.0, ap - an + margin)}


def finite_json(obj):
    """Convert non-finite metrics to null for standards-compliant JSON/HTML."""
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def snapshot(benchmark, labels, metrics, round_num, added=0, total=0, feedback=None):
    mapping = cluster_names(benchmark, labels)
    return {"round": round_num, "metrics": metrics, "new_triplets": added,
            "total_triplets": total, "feedback": feedback,
            "clusters": [mapping.get(int(k), f"cluster {k}") for k in labels]}


def write_report(output, payload):
    data = json.dumps(finite_json(payload), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HGDE | Triplet learning demo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101722;color:#e8edf5;font:16px system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:28px}h1{font-size:32px;margin:0}h2{font-size:20px;margin:0 0 12px}h3{margin:0 0 8px;font-size:16px}p{line-height:1.5;color:#b7c3d4;margin:8px 0}small{color:#b7c3d4}.panel{background:#192434;border:1px solid #34455a;border-radius:12px;padding:18px;margin-top:15px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.stat{padding:12px;background:#111b29;border-radius:8px}.stat strong{font-size:27px;display:block;font-variant-numeric:tabular-nums}.stat small{display:block}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button{background:#273c55;color:white;border:1px solid #516c8e;padding:9px 15px;border-radius:7px;cursor:pointer;font:inherit}button:disabled{opacity:.35;cursor:default}input[type=range]{flex:1;min-width:120px;accent-color:#70a8eb}.triplets{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.item{background:#111b29;padding:12px;border-radius:8px;overflow-wrap:anywhere}.dot{display:inline-block;border-radius:50%;height:10px;width:10px;margin-right:7px}.red{background:#e77b78}.blue{background:#70a8eb}.chips{display:flex;flex-wrap:wrap;gap:5px;max-height:175px;overflow:auto}.chip{font-size:12px;border:1px solid #41536b;border-radius:5px;padding:3px 6px;background:#111b29}.correct{color:#8cdeb5}.wrong{color:#ffaaa3}.muted{color:#b7c3d4}.cluster{padding:12px;border:1px solid #34455a;border-radius:8px;margin-bottom:10px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #34455a}td:not(:first-child),th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}a{color:#9dcaff}img{max-width:100%;border-radius:8px}svg{width:100%;height:auto} @media(max-width:700px){.grid,.stats,.triplets{grid-template-columns:1fr 1fr}main{padding:12px}}
</style></head><body><main>
<h1>Human Guided Dynamic Embeddings</h1><p>Red–blue Pokémon image clustering · Recorded experimental run of Benchmark 1</p>
<section class="panel"><h2>1. Inputs</h2><div class="stats" id="inputs"></div><p>Initial K-Means uses the original embeddings. Ground-truth color is used by the feedback simulator and evaluation, not provided as a classification target to the network.</p></section>
<section class="panel"><h2>2. Step through actual feedback and training</h2><div class="row"><button id="prev">Previous</button><input type="range" min="0" value="0" id="round"><button id="next">Next</button><strong id="roundTitle"></strong></div><div class="stats" id="stats" style="margin-top:12px"></div><div class="grid" style="margin-top:15px"><div><h3>Actual sampled triplet</h3><div id="feedback"></div></div><div><h3>Held-out test ARI by feedback round</h3><svg id="curve" viewBox="0 0 480 205" role="img" aria-label="Test ARI learning curve"></svg></div></div></section>
<section class="panel"><h2>3. Cluster assignments</h2><p>Cluster names are aligned using feedback-pool ground-truth labels for display only. Dot colors are actual metadata categories; asterisk (*) marks held-out items.</p><div class="grid"><div><h3>Before feedback</h3><div id="before"></div></div><div><h3 id="currentTitle">Current round</h3><div id="current"></div></div></div></section>
<section class="panel"><h2>4. Final output and generalization</h2><div id="finalStats" class="stats"></div><p id="corrected"></p><div id="examples"></div><p>All items are reclustered; held-out items are never included in explicit feedback triplets. A higher score is an empirical result, not guaranteed for every run.</p><div id="pca"></div></section>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), S=D.snapshots, items=D.items;
const $=id=>document.getElementById(id), esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=v=>v==null?'N/A':Number(v).toFixed(3);
const stat=(label,value)=>`<div class="stat"><small>${esc(label)}</small><strong>${esc(value)}</strong></div>`;
const dot=color=>`<span class="dot ${color==='red'?'red':'blue'}"></span>`;
$('inputs').innerHTML=stat('Pokémon',items.length)+stat('Embedding dimensions',D.dim)+stat('Feedback-pool items',items.filter(x=>!x.test).length)+stat('Held-out items',items.filter(x=>x.test).length);
$('round').max=S.length-1;
function clusterView(s){return ['red','blue',...new Set(s.clusters.filter(c=>!['red','blue'].includes(c)))].map(c=>{const members=items.filter((x,i)=>s.clusters[i]===c);let red=members.filter(x=>x.label==='red').length;let blue=members.filter(x=>x.label==='blue').length;return `<div class="cluster"><h3>${esc(c)}-aligned cluster · ${members.length} items</h3><p>${dot('red')}${red} red &nbsp; ${dot('blue')}${blue} blue</p><div class="chips">${members.map(x=>`<span class="chip ${x.label===c?'':'wrong'}">${dot(x.label)}${esc(x.name)}${x.test?'*':''}</span>`).join('')}</div></div>`}).join('')}
function curve(i){const w=480,h=205,l=44,r=465,t=12,b=171,lo=Math.min(0,...S.map(s=>s.metrics.test_ari??0));const x=j=>l+(r-l)*j/Math.max(1,S.length-1),y=v=>b-(b-t)*(v-lo)/(1-lo);const values=S.map((s,j)=>s.metrics.test_ari==null?null:[x(j),y(s.metrics.test_ari)]);const lines=values.filter(Boolean).map(p=>p.join(',')).join(' ');let grid=[lo,0,.25,.5,.75,1].filter((v,j,a)=>a.indexOf(v)===j).map(v=>`<path d="M${l} ${y(v)}H${r}" stroke="#34455a"/><text x="${l-6}" y="${y(v)+4}" text-anchor="end" fill="#b7c3d4" font-size="11">${v.toFixed(2)}</text>`).join('');$('curve').innerHTML=grid+`<polyline points="${lines}" fill="none" stroke="#70a8eb" stroke-width="2.5"/>`+values.map((p,j)=>p?`<circle cx="${p[0]}" cy="${p[1]}" r="${j===i?6:2.7}" fill="${j===i?'#f1c47c':'#70a8eb'}"/>`:'').join('')+`<text x="${l}" y="190" fill="#b7c3d4" font-size="12">0</text><text x="${r}" y="190" text-anchor="end" fill="#b7c3d4" font-size="12">${S.length-1}</text><text x="250" y="202" text-anchor="middle" fill="#b7c3d4" font-size="12">Feedback round</text>`}
function update(){const i=Number($('round').value),s=S[i],f=s.feedback;$('roundTitle').textContent=i===0?'Round 0 — before training':`Round ${i} / ${S.length-1}`;$('prev').disabled=i===0;$('next').disabled=i===S.length-1;$('stats').innerHTML=stat('Test ARI',fmt(s.metrics.test_ari))+stat('Test pairwise F1',fmt(s.metrics.test_pairwise_f1))+stat('New triplets',s.new_triplets)+stat('Accumulated triplets',s.total_triplets);if(f){$('feedback').innerHTML=`<div class="triplets">${['Anchor','Positive','Negative'].map((role,j)=>{const a=items[f.indices[j]];return `<div class="item"><small>${role}</small><h3>${dot(a.label)}${esc(a.name)}</h3><small>${esc(a.label)}</small></div>`}).join('')}</div><p>Anchor and positive came from different clusters. The sampled negative has a different true category.</p><table><thead><tr><th>Distance / loss</th><th>Before update</th><th>After update</th></tr></thead><tbody>${[['Anchor–positive','ap'],['Anchor–negative','an'],['Negative minus positive','gap'],['Triplet loss (one example)','triplet_loss']].map(([label,k])=>`<tr><td>${label}</td><td>${fmt(f.before[k])}</td><td>${fmt(f.after[k])}</td></tr>`).join('')}</tbody></table><p><small>Both distances use the network outputs immediately before and after this round's training; margin = ${D.margin}. Individual triplets need not improve monotonically.</small></p>`}else{$('feedback').innerHTML=`<p>${i===0?'Initial clusters before any feedback. Click Next to view the first real correction.':'No new valid triplet was sampled in this round. Previous triplets are retained if available.'}</p>`} $('currentTitle').textContent=`${i===0?'Round 0':`After round ${i}`}`;$('current').innerHTML=clusterView(s);curve(i)}
$('before').innerHTML=clusterView(S[0]);$('round').addEventListener('input',update);$('prev').onclick=()=>{$('round').value=Number($('round').value)-1;update()};$('next').onclick=()=>{$('round').value=Number($('round').value)+1;update()};
const final=S[S.length-1];$('finalStats').innerHTML=stat('Initial test ARI',fmt(S[0].metrics.test_ari))+stat('Final test ARI',fmt(final.metrics.test_ari))+stat('Initial test pairwise F1',fmt(S[0].metrics.test_pairwise_f1))+stat('Final test pairwise F1',fmt(final.metrics.test_pairwise_f1));
const fixed=items.filter((a,i)=>a.test&&S[0].clusters[i]!==a.label&&final.clusters[i]===a.label),lost=items.filter((a,i)=>a.test&&S[0].clusters[i]===a.label&&final.clusters[i]!==a.label);$('corrected').textContent=`${fixed.length} held-out items changed from incorrect to correct; ${lost.length} changed from correct to incorrect (using display-aligned cluster names).`;$('examples').innerHTML=fixed.length?fixed.slice(0,8).map(a=>`<div class="row" style="margin:8px 0">${dot(a.label)}<strong>${esc(a.name)}</strong><span class="wrong">${esc(S[0].clusters[a.index])} cluster</span> → <span class="correct">${esc(final.clusters[a.index])} cluster</span><small>held out</small></div>`).join(''):'<p>No held-out correction was observed in this run.</p>';
if(D.pca_png){$('pca').innerHTML=`<h3>3D PCA: baseline vs. final embeddings</h3><img alt="PCA visualization of original and transformed embeddings" src="${esc(D.pca_png)}"><p><small>Separate PCA bases; visualization only.</small></p>${D.pca_html?`<a href="${esc(D.pca_html)}" target="_blank">Open interactive 3D visualization</a>`:''}`};update();
</script></main></body></html>'''
    output.write_text(page.replace('__PAYLOAD__', data), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'results' / 'demo')
    parser.add_argument('--db_path', type=Path, default=ROOT / 'data' / 'pokemon_db')
    parser.add_argument('--no_pca', action='store_true', help='Skip repository PCA viewer')
    parser.add_argument('--verbose', action='store_true', help='Show epoch progress')
    args = parser.parse_args()
    if args.rounds < 1 or args.epochs < 1:
        parser.error('rounds and epochs must be positive')

    from src.utils.data.benchmarks import PokemonBenchmark
    from src.utils.clusterings import KMeansClusterer
    from src.utils.adapters import JayAdapter
    from src.utils.eval import TripletEval
    from src.utils.state import ClusterState
    from src.utils.metrics import all_metrics

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    margin = 0.2
    settings = {'seed': args.seed, 'epochs': args.epochs, 'rounds': args.rounds,
                'hidden_size': 128, 'lr': 0.003, 'scaling_factor': 0.05,
                'batch_size': 32, 'preservation_weight': 0.5,
                'margin': margin, 'triplets_per_round': 64,
                'model': 'triplet', 'eval': 'triplet', 'clusterer': 'kmeans'}
    # Same dataset, split seed and K-Means seed as Benchmark 1.
    benchmark = PokemonBenchmark(args.db_path, 'image_vector', 'color', 0.20,
                                 categories=['red', 'blue'], seed=0)
    adapter = JayAdapter(KMeansClusterer(2, random_state=0), epochs=args.epochs,
                         learning_rate=0.003, dimensions=benchmark.embeddings.shape[1],
                         hidden_size=128, scaling_factor=0.05, verbose=args.verbose)
    evaluator = TripletEval(batch_size=32, margin=margin, preservation_weight=0.5,
                            triplets_per_round=64)
    state = ClusterState(benchmark, evaluator, adapter, verbose=False)
    evaluator.setup_data(benchmark)
    adapter.setup_predictions(benchmark)
    state.baseline_embeddings = adapter.predictions.embeddings.copy()
    state.baseline_clusters = adapter.predictions.labels.copy()
    items = [{'index': i, 'name': str(m.get('name') or f'Item {benchmark.ids[i]}'),
              'label': str(benchmark.true_labels[i]), 'test': bool(benchmark.test_mask[i])}
             for i, m in enumerate(benchmark.metadata)]
    baseline = all_metrics(state.baseline_embeddings, state.baseline_clusters,
                           benchmark.true_labels, benchmark.test_mask, state.auc_pairs)
    snapshots = [snapshot(benchmark, state.baseline_clusters, baseline, 0)]
    print('\nHGDE DEMO | Triplet Learning Model | Benchmark 1', flush=True)
    print(f'INPUT: {len(items)} Pokemon image embeddings, dimension {benchmark.embeddings.shape[1]}')
    print(f'Feedback pool: {sum(not x["test"] for x in items)} | Held out: {int(benchmark.test_mask.sum())}')
    print(f'Round 0: Test ARI={baseline["test_ari"]:.4f}, pairwise F1={baseline["test_pairwise_f1"]:.4f}', flush=True)

    for round_num in range(1, args.rounds + 1):
        # Exactly the same sampling/accumulation as TripletEval.update().
        # Kept explicit here to display the feedback and handle an empty dataset safely.
        new = benchmark.sample_triplets(adapter.predictions.labels, count=evaluator.triplets_per_round)
        evaluator.dataset.append_data(new)
        total = len(evaluator.dataset)
        feedback = None
        print(f'\nROUND {round_num}/{args.rounds}: {len(new)} new triplets, {total} accumulated', flush=True)
        if new:
            a, p, n = map(int, new[0])
            assert not any(benchmark.test_mask[i] for triplet in new for i in triplet)
            print(f'  Anchor: {items[a]["name"]} ({items[a]["label"]})')
            print(f'  Positive: {items[p]["name"]} ({items[p]["label"]})')
            print(f'  Negative: {items[n]["name"]} ({items[n]["label"]})')
            # Compare the SAME model before/after this optimizer update, not raw
            # baseline embeddings vs. model outputs (especially important at round 1).
            adapter.model.eval()
            with torch.no_grad():
                pre = adapter.model(torch.as_tensor(benchmark.embeddings)).cpu().numpy()
            feedback = {'indices': [a, p, n], 'before': distances(pre, (a, p, n), margin)}
        if total:
            if evaluator.loader is None:
                evaluator.setup_loader()
            losses = adapter.learn(evaluator)
            adapter.predict(benchmark)
        else:
            losses = None
            print('  No valid training triplets yet; keeping initial clusters.')
        if feedback:
            feedback['after'] = distances(adapter.predictions.embeddings, feedback['indices'], margin)
            for key, label in [('ap','Anchor-positive distance'), ('an','Anchor-negative distance'), ('triplet_loss','Example triplet loss')]:
                print(f'  {label}: {feedback["before"][key]:.4f} -> {feedback["after"][key]:.4f}')
        metrics = state.log_results(adapter.predictions.labels, losses,
                                    adapter.predictions.embeddings, benchmark.embeddings)
        snapshots.append(snapshot(benchmark, adapter.predictions.labels, metrics, round_num,
                                  len(new), total, feedback))
        print(f'  Test ARI={metrics["test_ari"]:.4f} | Test pairwise F1={metrics["test_pairwise_f1"]:.4f}', flush=True)

    bundle = state.save_visualization_data(output / 'embeddings', settings)
    data = {'settings': settings, 'dim': benchmark.embeddings.shape[1], 'margin': margin,
            'items': items, 'snapshots': snapshots}
    with (output / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['round', 'new_triplets', 'total_triplets', 'test_ari', 'test_f1', 'test_pairwise_f1', 'test_pair_auc', 'loss']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in snapshots:
            row = {k: s[k] for k in fields[:3]}
            row.update({k: finite_json(s['metrics'].get(k)) for k in fields[3:]})
            writer.writerow(row)
    # Write a report before optional PCA so the demo survives plotting failures.
    def save_report():
        (output / 'demo_results.json').write_text(json.dumps(finite_json(data), indent=2, allow_nan=False), encoding='utf-8')
        write_report(output / 'demo.html', data)
    save_report()
    if not args.no_pca:
        viewer = ROOT / 'visualization' / 'visualize_embeddings_using_pca.py'
        pca_dir = output / 'pca'
        if viewer.is_file():
            try:
                subprocess.run([sys.executable, str(viewer), '--input-dir', str(bundle),
                                '--output-dir', str(pca_dir), '--interactive'], cwd=ROOT, check=True)
                png = pca_dir / 'pca_baseline_transformed_3d.png'
                html = pca_dir / 'pca_baseline_transformed_interactive.html'
                if png.is_file():
                    data['pca_png'] = png.relative_to(output).as_posix()
                if html.is_file():
                    data['pca_html'] = html.relative_to(output).as_posix()
                save_report()
            except subprocess.CalledProcessError as exc:
                print(f'PCA failed ({exc.returncode}); the core demo report was still saved.')
        else:
            print(f'PCA viewer not found: {viewer}; core demo saved.')
    initial, final = snapshots[0], snapshots[-1]
    fixed = [i for i, x in enumerate(items) if x['test'] and initial['clusters'][i] != x['label'] and final['clusters'][i] == x['label']]
    print('\nOUTPUT: personalized embeddings and updated clusters')
    print(f'Test ARI: {initial["metrics"]["test_ari"]:.4f} -> {final["metrics"]["test_ari"]:.4f}')
    print(f'Held-out items corrected: {len(fixed)}')
    for i in fixed[:5]:
        print(f'  {items[i]["name"]}: {initial["clusters"][i]} -> {final["clusters"][i]} (held out)')
    print(f'\nOpen this report in your browser: {output / "demo.html"}')


if __name__ == '__main__':
    main()
