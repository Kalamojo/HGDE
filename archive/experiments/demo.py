# This script runs a demo for our final presentation that creates an interactive HTML report of some of the key benchmarks and results

from __future__ import annotations

import argparse
import csv
import json
import random
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Just for the demo, we identify the clusters with their true labels which would not be available in a real-world scenario, but this is just for demonstration purposes
def cluster_names(benchmark, predictions):
    # Align arbitrary cluster IDs with class names using feedback-pool labels only
    # This is for displaying results, not training or assigning clusters
    classes = np.unique(benchmark.true_labels)
    clusters = np.unique(predictions)
    pool = ~benchmark.test_mask
    # Build an overlap table with one row per predicted cluster and one column per true color. Count only items in the feedback pool
    counts = np.array([
        [np.count_nonzero(pool & (predictions == k) & (benchmark.true_labels == c))
         for c in classes] for k in clusters
    ])
    # Minimize negative overlap to find the one-to-one match with the most agreements
    rows, cols = linear_sum_assignment(-counts)
    return {int(clusters[r]): str(classes[c]) for r, c in zip(rows, cols)}


def distances(vectors, triplet, margin):
    # Measure anchor-to-positive and anchor-to-negative Euclidean distances
    a, p, n = triplet
    ap = float(np.linalg.norm(vectors[a] - vectors[p]))
    an = float(np.linalg.norm(vectors[a] - vectors[n]))
    # The example triplet loss is zero once the distance gap reaches the margin
    return {"ap": ap, "an": an, "gap": an - ap,
            "triplet_loss": max(0.0, ap - an + margin)}


def finite_json(obj):
    # Convert non-finite metrics to null for standards-compliant JSON/HTML
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    # Convert NumPy scalar values to types the standard JSON encoder accepts
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def snapshot(benchmark, labels, metrics, round_num, added=0, total=0, feedback=None):
    # Save the metrics, displayed memberships, and example feedback for one round
    # Memberships follow the same item order as the report metadata and PCA points
    mapping = cluster_names(benchmark, labels)
    return {"round": round_num, "metrics": metrics, "new_triplets": added,
            "total_triplets": total, "feedback": feedback,
            "clusters": [mapping.get(int(k), f"cluster {k}") for k in labels]}



def shared_pca(embedding_history):
    # Fit one 3D projection on all recorded rounds, then use it for every plot.
    # PCA is visualization-only and is computed after training has finished.

    # Stack all rounds for one PCA fit, then restore the round and item axes
    n = len(embedding_history[0])
    combined = np.concatenate(embedding_history, axis=0)
    pca = PCA(n_components=3, svd_solver='randomized', random_state=0)
    coordinates = pca.fit_transform(combined).reshape(len(embedding_history), n, 3)
    # A single origin and scale for both plots, including during rotation.
    flat = coordinates.reshape(-1, 3)
    center = (flat.min(axis=0) + flat.max(axis=0)) / 2
    # Use a positive radius even if all points have identical coordinates
    radius = max(float(np.linalg.norm(flat - center, axis=1).max()), 1e-9)
    return {'coordinates': coordinates.round(6).tolist(),
            'center': center.tolist(), 'radius': radius,
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist()}


def write_report(output, payload):
    # Embed the recorded run in the HYML so the browser can replay it locally
    # Escape "<" so a value containing a script end tag cannot close the data block
    data = json.dumps(finite_json(payload), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HGDE | Triplet learning demo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101722;color:#e8edf5;font:16px system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:28px}h1{font-size:32px;margin:0}h2{font-size:20px;margin:0 0 12px}h3{margin:0 0 8px;font-size:16px}p{line-height:1.5;color:#b7c3d4;margin:8px 0}small{color:#b7c3d4}.panel{background:#192434;border:1px solid #34455a;border-radius:12px;padding:18px;margin-top:15px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.stat{padding:12px;background:#111b29;border-radius:8px}.stat strong{font-size:27px;display:block;font-variant-numeric:tabular-nums}.stat small{display:block}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button{background:#273c55;color:white;border:1px solid #516c8e;padding:9px 15px;border-radius:7px;cursor:pointer;font:inherit}button:disabled{opacity:.35;cursor:default}input[type=range]{flex:1;min-width:120px;accent-color:#70a8eb}.triplets{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.item{background:#111b29;padding:12px;border-radius:8px;overflow-wrap:anywhere}.dot{display:inline-block;border-radius:50%;height:10px;width:10px;margin-right:7px}.red{background:#e77b78}.blue{background:#70a8eb}.green{background:#78c79a}.brown{background:#bd9271}.unknown{background:#b7c3d4}.chips{display:flex;flex-wrap:wrap;gap:5px;max-height:175px;overflow:auto}.chip{font-size:12px;border:1px solid #41536b;border-radius:5px;padding:3px 6px;background:#111b29}.correct{color:#8cdeb5}.wrong{color:#ffaaa3}.muted{color:#b7c3d4}.cluster{padding:12px;border:1px solid #34455a;border-radius:8px;margin-bottom:10px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #34455a}td:not(:first-child),th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}a{color:#9dcaff}img{max-width:100%;border-radius:8px}svg{width:100%;height:auto} @media(max-width:700px){.grid,.stats,.triplets{grid-template-columns:1fr 1fr}main{padding:12px}}
.pca-plot{background:#111b29;border:1px solid #34455a;border-radius:8px;touch-action:none;cursor:grab;display:block}.pca-plot:active{cursor:grabbing}.pca-point{cursor:crosshair}.pca-controls select{background:#273c55;color:white;border:1px solid #516c8e;border-radius:6px;padding:8px;font:inherit}.pca-controls label{font-size:14px}.pca-controls{margin-bottom:12px}.pca-layout{margin-top:12px}@media(max-width:700px){.pca-layout{grid-template-columns:1fr}}
</style></head><body><main>
<h1>Human Guided Dynamic Embeddings</h1><p id="subtitle"></p><p id="otherReport" hidden></p>
<section class="panel"><h2>1. Inputs</h2><div class="stats" id="inputs"></div><p id="modalityInfo"></p><p>Initial K-Means uses the original embeddings. Ground-truth color is used by the feedback simulator and evaluation, not provided as a classification target to the network.</p></section>
<section class="panel"><h2>2. Step through actual feedback and training</h2><div class="row"><button id="prev">Previous</button><input type="range" min="0" value="0" id="round"><button id="next">Next</button><strong id="roundTitle"></strong></div><div class="stats" id="stats" style="margin-top:12px"></div><div class="grid" style="margin-top:15px"><div><h3>Actual sampled triplet</h3><div id="feedback"></div></div><div><h3>Held-out test ARI by feedback round</h3><svg id="curve" viewBox="0 0 480 205" role="img" aria-label="Test ARI learning curve"></svg></div></div></section>
<section class="panel"><h2>3. Cluster assignments</h2><p>Cluster names are aligned using feedback-pool ground-truth labels for display only. Dot colors are actual metadata categories; asterisk (*) marks held-out items.</p><div class="grid"><div><h3>Before feedback</h3><div id="before"></div></div><div><h3 id="currentTitle">Current round</h3><div id="current"></div></div></div></section>
<section class="panel" id="roundPcaPanel" hidden><h2>4. Embedding space — interactive 3D PCA</h2>
<p>Move the feedback slider above to see actual embeddings at each round. Drag either plot to rotate both; use the zoom controls to inspect the points. The original plot remains the reference.</p>
<div class="row pca-controls"><label for="pcaColors">Color points by:</label><select id="pcaColors"><option value="label">Actual color</option><option value="cluster">Predicted cluster</option></select><button id="pcaZoomOut" aria-label="Zoom out">−</button><button id="pcaZoomIn" aria-label="Zoom in">+</button><button id="pcaReset">Reset view</button><span id="pcaLegend"></span></div>
<div class="row"><button id="pcaPrev">Previous round</button><input type="range" min="0" value="0" id="pcaRound" aria-label="PCA feedback round"><button id="pcaNext">Next round</button><strong id="pcaRoundTitle"></strong></div>
<div class="grid pca-layout"><div><h3>Original embeddings — Round 0</h3><svg class="pca-plot" id="pcaBefore" viewBox="0 0 480 350" role="img" aria-label="Original embedding PCA"></svg></div><div><h3 id="pcaCurrentTitle">Current embeddings</h3><svg class="pca-plot" id="pcaCurrent" viewBox="0 0 480 350" role="img" aria-label="Current embedding PCA"></svg></div></div>
<p id="pcaVariance"></p><p><small>One PCA fit across all recorded rounds, with a shared center, scale, and viewing angle. Hover over a point for its name, true color, predicted cluster, held-out status, and modality (for mixed inputs). Squares mark held-out items. Gold outlines identify the current sampled triplet (if any). PCA is for visualization only; K-Means operates on all 1024 dimensions.</small></p></section>
<section class="panel"><h2>5. Final output and generalization</h2><div id="finalStats" class="stats"></div><p id="corrected"></p><div id="examples"></div><p>All items are reclustered; held-out items are never included in explicit feedback triplets. A higher score is an empirical result, not guaranteed for every run.</p><div id="pca"></div></section>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), S=D.snapshots, items=D.items;
const $=id=>document.getElementById(id), esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=v=>v==null?'N/A':Number(v).toFixed(3);
const stat=(label,value)=>`<div class="stat"><small>${esc(label)}</small><strong>${esc(value)}</strong></div>`;
const categories=D.categories, colors={red:'#e77b78',blue:'#70a8eb',green:'#78c79a',brown:'#bd9271'};
const dot=color=>`<span class="dot ${Object.hasOwn(colors,color)?color:'unknown'}"></span>`;
const titleCase=s=>s.charAt(0).toUpperCase()+s.slice(1);
const task=categories.map(titleCase).join('–');
document.title=`HGDE | Benchmark ${D.benchmark_id} | ${task}`;
const mixed=[3,10].includes(D.benchmark_id);
$('subtitle').textContent=`Benchmark ${D.benchmark_id} · ${task} Pokémon ${mixed?'mixed image/text':'image'} clustering · Recorded experimental run (not live training)`;
if(D.report_links?.length){$('otherReport').hidden=false;$('otherReport').innerHTML=D.report_links.map(link=>`<a href="${esc(link.href)}">Open Benchmark ${esc(link.id)} demo</a>`).join(' &nbsp; · &nbsp; ');}
const modalityTag=a=>mixed?` <small>(${esc(a.modality)})</small>`:'';
if(mixed){$('modalityInfo').textContent=`Mixed inputs: ${items.filter(a=>a.modality==='image').length} image embeddings and ${items.filter(a=>a.modality==='text').length} text embeddings. Each Pokémon uses exactly one modality, selected with the benchmark's fixed random seed before filtering by color. No concatenation or averaging.`;}else{$('modalityInfo').textContent='Every Pokémon is represented by its image embedding.';}

$('inputs').innerHTML=stat('Pokémon',items.length)+stat('Embedding dimensions',D.dim)+stat('Feedback-pool items',items.filter(x=>!x.test).length)+stat('Held-out items',items.filter(x=>x.test).length);
$('round').max=S.length-1;
function clusterView(s){return [...new Set([...categories,...s.clusters])].map(c=>{const members=items.filter((x,i)=>s.clusters[i]===c);const counts=categories.map(label=>`${dot(label)}${members.filter(x=>x.label===label).length} ${esc(label)}`).join(' &nbsp; ');return `<div class="cluster"><h3>${esc(c)}-aligned cluster · ${members.length} items</h3><p>${counts}</p><div class="chips">${members.map(x=>`<span class="chip ${x.label===c?'':'wrong'}">${dot(x.label)}${esc(x.name)}${x.test?'*':''}${modalityTag(x)}</span>`).join('')}</div></div>`}).join('')}
function curve(i){const w=480,h=205,l=44,r=465,t=12,b=171,lo=Math.min(0,...S.map(s=>s.metrics.test_ari??0));const x=j=>l+(r-l)*j/Math.max(1,S.length-1),y=v=>b-(b-t)*(v-lo)/(1-lo);const values=S.map((s,j)=>s.metrics.test_ari==null?null:[x(j),y(s.metrics.test_ari)]);const lines=values.filter(Boolean).map(p=>p.join(',')).join(' ');let grid=[lo,0,.25,.5,.75,1].filter((v,j,a)=>a.indexOf(v)===j).map(v=>`<path d="M${l} ${y(v)}H${r}" stroke="#34455a"/><text x="${l-6}" y="${y(v)+4}" text-anchor="end" fill="#b7c3d4" font-size="11">${v.toFixed(2)}</text>`).join('');$('curve').innerHTML=grid+`<polyline points="${lines}" fill="none" stroke="#70a8eb" stroke-width="2.5"/>`+values.map((p,j)=>p?`<circle cx="${p[0]}" cy="${p[1]}" r="${j===i?6:2.7}" fill="${j===i?'#f1c47c':'#70a8eb'}"/>`:'').join('')+`<text x="${l}" y="190" fill="#b7c3d4" font-size="12">0</text><text x="${r}" y="190" text-anchor="end" fill="#b7c3d4" font-size="12">${S.length-1}</text><text x="250" y="202" text-anchor="middle" fill="#b7c3d4" font-size="12">Feedback round</text>`}
function update(){const i=Number($('round').value),s=S[i],f=s.feedback;$('roundTitle').textContent=i===0?'Round 0 — before training':`Round ${i} / ${S.length-1}`;$('prev').disabled=i===0;$('next').disabled=i===S.length-1;$('stats').innerHTML=stat('Test ARI',fmt(s.metrics.test_ari))+stat('Test pairwise F1',fmt(s.metrics.test_pairwise_f1))+stat('New triplets',s.new_triplets)+stat('Accumulated triplets',s.total_triplets);if(f){$('feedback').innerHTML=`<div class="triplets">${['Anchor','Positive','Negative'].map((role,j)=>{const a=items[f.indices[j]];return `<div class="item"><small>${role}</small><h3>${dot(a.label)}${esc(a.name)}</h3><small>${esc(a.label)}${mixed?` · ${esc(a.modality)} embedding`:``}</small></div>`}).join('')}</div><p>Anchor and positive came from different clusters. The sampled negative has a different true category.</p><table><thead><tr><th>Distance / loss</th><th>Before update</th><th>After update</th></tr></thead><tbody>${[['Anchor–positive','ap'],['Anchor–negative','an'],['Negative minus positive','gap'],['Triplet loss (one example)','triplet_loss']].map(([label,k])=>`<tr><td>${label}</td><td>${fmt(f.before[k])}</td><td>${fmt(f.after[k])}</td></tr>`).join('')}</tbody></table><p><small>Both distances use the network outputs immediately before and after this round's training; margin = ${D.margin}. Individual triplets need not improve monotonically.</small></p>`}else{$('feedback').innerHTML=`<p>${i===0?'Initial clusters before any feedback. Click Next to view the first real correction.':'No new valid triplet was sampled in this round. Previous triplets are retained if available.'}</p>`} $('currentTitle').textContent=`${i===0?'Round 0':`After round ${i}`}`;$('current').innerHTML=clusterView(s);curve(i);drawPca(i)}
$('before').innerHTML=clusterView(S[0]);$('round').addEventListener('input',update);$('prev').onclick=()=>{$('round').value=Number($('round').value)-1;update()};$('next').onclick=()=>{$('round').value=Number($('round').value)+1;update()};
const final=S[S.length-1];$('finalStats').innerHTML=stat('Initial test ARI',fmt(S[0].metrics.test_ari))+stat('Final test ARI',fmt(final.metrics.test_ari))+stat('Initial test pairwise F1',fmt(S[0].metrics.test_pairwise_f1))+stat('Final test pairwise F1',fmt(final.metrics.test_pairwise_f1));
const fixed=items.filter((a,i)=>a.test&&S[0].clusters[i]!==a.label&&final.clusters[i]===a.label),lost=items.filter((a,i)=>a.test&&S[0].clusters[i]===a.label&&final.clusters[i]!==a.label);$('corrected').textContent=`${fixed.length} held-out items changed from incorrect to correct; ${lost.length} changed from correct to incorrect (using display-aligned cluster names).`;$('examples').innerHTML=fixed.length?fixed.slice(0,8).map(a=>`<div class="row" style="margin:8px 0">${dot(a.label)}<strong>${esc(a.name)}${modalityTag(a)}</strong><span class="wrong">${esc(S[0].clusters[a.index])} cluster</span> → <span class="correct">${esc(final.clusters[a.index])} cluster</span><small>held out</small></div>`).join(''):'<p>No held-out correction was observed in this run.</p>';

// Both panels share a single camera and the same PCA coordinate system.
let yaw=-0.65, pitch=0.38, zoom=1, drag=null;
function projectPca(v){
  const C=D.round_pca.center, x=v[0]-C[0], y=v[1]-C[1], z=v[2]-C[2];
  const X=Math.cos(yaw)*x-Math.sin(yaw)*y, Y=Math.sin(yaw)*x+Math.cos(yaw)*y;
  const Z=Math.cos(pitch)*z-Math.sin(pitch)*Y, depth=Math.cos(pitch)*Y+Math.sin(pitch)*z;
  const scale=140*zoom/D.round_pca.radius;
  return [240+X*scale,175-Z*scale,depth];
}
function pcaPlot(id,round,selected){
  const P=D.round_pca, s=S[round], mode=$('pcaColors').value, active=S[selected].feedback?.indices??[];
  const center=P.center, origin=projectPca(center), axisLen=P.radius*0.85;
  let markup='';
  for(let k=0;k<3;k++){
    const end=center.slice(), start=center.slice();end[k]+=axisLen;start[k]-=axisLen;
    const a=projectPca(start), b=projectPca(end);
    markup+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#62758c" stroke-width="1" stroke-opacity=".65"/><text x="${b[0]}" y="${b[1]-5}" font-size="11" fill="#b7c3d4" text-anchor="middle">PC${k+1}</text>`;
  }
  const points=P.coordinates[round].map((v,i)=>({i,p:projectPca(v)})).sort((a,b)=>a.p[2]-b.p[2]);
  for(const {i,p} of points){
    const a=items[i], cat=mode==='label'?a.label:s.clusters[i], color=colors[cat]??'#b7c3d4', role=active.indexOf(i), highlighted=role>=0;
    const title=esc(`${a.name}${mixed?' | Modality: '+a.modality:''} | True color: ${a.label} | Cluster: ${s.clusters[i]} | ${a.test?'Held out':'Feedback pool'}${highlighted?' | '+['Anchor','Positive','Negative'][role]:''}`);
    const outline=highlighted?'#f1c47c':'#101722', r=highlighted?5:3.6;
    const attrs=`class="pca-point" fill="${color}" fill-opacity=".88" stroke="${outline}" stroke-width="${highlighted?2:0.7}"`;
    markup+=a.test?`<rect x="${p[0]-r}" y="${p[1]-r}" width="${r*2}" height="${r*2}" ${attrs}><title>${title}</title></rect>`:`<circle cx="${p[0]}" cy="${p[1]}" r="${r}" ${attrs}><title>${title}</title></circle>`;
  }
  $(id).innerHTML=markup;
}
function drawPca(i){
  if(!D.round_pca)return;
  $('pcaRound').value=i;$('pcaPrev').disabled=i===0;$('pcaNext').disabled=i===S.length-1;
  $('pcaRoundTitle').textContent=`Round ${i} / ${S.length-1}`;
  $('pcaCurrentTitle').textContent=i===0?'Current embeddings — Round 0':`Transformed embeddings — Round ${i}`;
  $('pcaLegend').innerHTML=categories.map(c=>dot(c)+esc(titleCase(c))).join(' &nbsp; ');
  pcaPlot('pcaBefore',0,i);pcaPlot('pcaCurrent',i,i);
}
if(D.round_pca){
  $('roundPcaPanel').hidden=false;$('pcaRound').max=S.length-1;
  const ratios=D.round_pca.explained_variance_ratio;
  $('pcaVariance').textContent='Shared PCA variance explained: '+ratios.map((v,i)=>`PC${i+1}: ${(v*100).toFixed(1)}%`).join(' · ')+` · Total: ${(ratios.reduce((a,b)=>a+b,0)*100).toFixed(1)}%`;
  const redraw=()=>drawPca(Number($('round').value));
  const go=i=>{$('round').value=Math.max(0,Math.min(S.length-1,i));update()};
  $('pcaRound').addEventListener('input',()=>go(Number($('pcaRound').value)));
  $('pcaPrev').onclick=()=>go(Number($('round').value)-1);$('pcaNext').onclick=()=>go(Number($('round').value)+1);
  $('pcaColors').onchange=redraw;
  $('pcaZoomIn').onclick=()=>{zoom=Math.min(3,zoom*1.2);redraw()};
  $('pcaZoomOut').onclick=()=>{zoom=Math.max(.5,zoom/1.2);redraw()};
  $('pcaReset').onclick=()=>{yaw=-.65;pitch=.38;zoom=1;redraw()};
  for(const id of ['pcaBefore','pcaCurrent']){
    const el=$(id);
    el.addEventListener('pointerdown',e=>{drag={id,x:e.clientX,y:e.clientY};el.setPointerCapture(e.pointerId)});
    el.addEventListener('pointermove',e=>{if(!drag||drag.id!==id)return;yaw+=(e.clientX-drag.x)*.008;pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+(e.clientY-drag.y)*.008));drag.x=e.clientX;drag.y=e.clientY;redraw()});
    for(const event of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(event,()=>{drag=null});
  }
}

if(D.pca_png){$('pca').innerHTML=`<h3>3D PCA: baseline vs. final embeddings</h3><img alt="PCA visualization of original and transformed embeddings" src="${esc(D.pca_png)}"><p><small>Separate PCA bases in this legacy final-only view; use the round-linked plots above for consistent comparisons.</small></p>${D.pca_html?`<a href="${esc(D.pca_html)}" target="_blank">Open interactive 3D visualization</a>`:''}`};update();
</script></main></body></html>'''
    output.write_text(page.replace('__PAYLOAD__', data), encoding='utf-8')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['1', '3', '6', '10', 'both', 'all'], default='10',
                        help='Run 1, 3, 6, 10 (default), both (1 and 6), or all four')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--scaling_factor', type=float, default=0.05)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--preservation_weight', type=float, default=0.5)
    parser.add_argument('--margin', type=float, default=0.2)
    parser.add_argument('--triplets_per_round', type=int, default=64)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'results' / 'demo')
    parser.add_argument('--db_path', type=Path, default=ROOT / 'data' / 'pokemon_db')
    parser.add_argument('--no_pca', action='store_true', help='Skip round-linked and repository PCA visualizations')
    parser.add_argument('--verbose', action='store_true', help='Show epoch progress')
    args = parser.parse_args()
    # Check for invalid hyperparameter values before running any benchmarks
    if args.rounds < 1 or args.epochs < 1:
        parser.error('rounds and epochs must be positive')
    if min(args.hidden_size, args.batch_size, args.triplets_per_round) < 1:
        parser.error('hidden_size, batch_size and triplets_per_round must be positive')
    if not np.isfinite([args.lr, args.scaling_factor, args.preservation_weight, args.margin]).all():
        parser.error('hyperparameters must be finite')
    if args.lr <= 0 or args.scaling_factor < 0 or args.preservation_weight < 0 or not 0 < args.margin <= 2:
        parser.error('require lr > 0, scaling_factor >= 0, preservation_weight >= 0, and 0 < margin <= 2')

    # Run the selected benchmarks and generate HTML reports
    output = args.output_dir.resolve()
    reports = {}
    selected = {'both': [1, 6], 'all': [1, 3, 6, 10]}.get(args.benchmark)
    if selected is None:
        selected = [int(args.benchmark)]
    directories = {1: output, 3: output / 'benchmark3', 6: output / 'benchmark6', 10: output / 'benchmark10'}
    paths = {i: folder / 'demo.html' for i, folder in directories.items()}
    # Run the selected image-only or mixed-modality benchmarks with 2 or 4 colors
    for i in selected:
        categories = ['red', 'blue'] if i in (1, 3) else ['red', 'blue', 'green', 'brown']
        reports[i] = run_benchmark(args, i, categories, directories[i])

    # Add links to other reports in each HTML file, so the user can open them all from any one page
    for i, payload in reports.items():
        links = [{'id': j, 'href': Path(os.path.relpath(path, paths[i].parent)).as_posix()} for j, path in paths.items() if j != i and path.is_file()]
        if links:
            write_report(paths[i], dict(payload, report_links=links))
    print('\nGenerated reports:')
    for i in reports:
        print(f'  Benchmark {i}: {paths[i]}')

def run_benchmark(args, benchmark_id, categories, output):
    # Load the repo components needed to train and evaluate one benchmark
    from src.utils.data.benchmarks import PokemonBenchmark
    from src.utils.clusterings import KMeansClusterer
    from src.utils.adapters import JayAdapter
    from src.utils.eval import TripletEval
    from src.utils.state import ClusterState
    from src.utils.metrics import all_metrics

    # Set the random seeds for reproducibility and prepare the output directory
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    margin = args.margin
    settings = {'seed': args.seed, 'epochs': args.epochs, 'rounds': args.rounds,
                'hidden_size': args.hidden_size, 'lr': args.lr, 'scaling_factor': args.scaling_factor,
                'batch_size': args.batch_size, 'preservation_weight': args.preservation_weight,
                'margin': margin, 'triplets_per_round': args.triplets_per_round,
                'model': 'triplet', 'eval': 'triplet', 'clusterer': 'kmeans',
                'benchmark_id': benchmark_id, 'categories': categories, 'k': len(categories)}
    # Match the original benchmark runner exactly: benchmarks 3 and 10 select one image/text vector per row; benchmarks 1 and 6 use image vectors only.
    vector = ['image_vector', 'text_vector'] if benchmark_id in (3, 10) else 'image_vector'
    settings['vector_col'] = vector
    benchmark = PokemonBenchmark(args.db_path, vector, 'color', 0.20, categories=categories, seed=0)
    # The current loader calls with_row_index() BEFORE filtering and uses default_rng(seed).integers(0, 2, size=len(df)) to choose each modality.
    # Reproduce the prefix using the original row indices for display only.
    # This does not modify the embeddings or consume the feedback RNG.
    if benchmark_id in (3, 10):
        ids = np.asarray(benchmark.ids, dtype=np.int64)
        selected_columns = np.random.default_rng(benchmark.seed).integers(0, 2, size=int(ids.max()) + 1)
        modalities = ['image' if selected_columns[i] == 0 else 'text' for i in ids]
    else:
        modalities = ['image'] * len(benchmark.ids)
    # Use the same KMeans clusterer and adapter as the original benchmark runner, with the same hyperparameters
    adapter = JayAdapter(KMeansClusterer(len(categories), random_state=0), epochs=args.epochs,
                         learning_rate=args.lr, dimensions=benchmark.embeddings.shape[1],
                         hidden_size=args.hidden_size, scaling_factor=args.scaling_factor, verbose=args.verbose)
    evaluator = TripletEval(batch_size=args.batch_size, margin=margin, preservation_weight=args.preservation_weight,
                            triplets_per_round=args.triplets_per_round)
    state = ClusterState(benchmark, evaluator, adapter, verbose=False)
    # Initialize the feedback dataset and cluster the original embeddings
    evaluator.setup_data(benchmark)
    adapter.setup_predictions(benchmark)
    state.baseline_embeddings = adapter.predictions.embeddings.copy()
    state.baseline_clusters = adapter.predictions.labels.copy()
    # Prepare display metadata in embedding row order for the browser
    items = [{'index': i, 'name': str(m.get('name') or f'Item {benchmark.ids[i]}'),
              'label': str(benchmark.true_labels[i]), 'test': bool(benchmark.test_mask[i]),
              'modality': modalities[i]}
             for i, m in enumerate(benchmark.metadata)]
    # Record round zero before training so later rounds share the same reference
    baseline = all_metrics(state.baseline_embeddings, state.baseline_clusters, benchmark.true_labels, benchmark.test_mask, state.auc_pairs)
    snapshots = [snapshot(benchmark, state.baseline_clusters, baseline, 0)]
    embedding_history = [] if args.no_pca else [state.baseline_embeddings.copy()]
    print(f'\nHGDE DEMO | Benchmark {benchmark_id} | {categories}', flush=True)
    print(f'INPUT: {len(items)} Pokemon embeddings, dimension {benchmark.embeddings.shape[1]}')
    print(f'Modalities: {modalities.count("image")} image | {modalities.count("text")} text')
    print(f'Feedback pool: {sum(not x["test"] for x in items)} | Held out: {int(benchmark.test_mask.sum())}')
    print(f'Round 0: Test ARI={baseline["test_ari"]:.4f}, pairwise F1={baseline["test_pairwise_f1"]:.4f}', flush=True)

    for round_num in range(1, args.rounds + 1):
        # Exactly the same sampling/accumulation as TripletEval.update()
        # Kept explicit here to display the feedback and handle an empty dataset safely
        new = benchmark.sample_triplets(adapter.predictions.labels, count=evaluator.triplets_per_round)
        evaluator.dataset.append_data(new)
        total = len(evaluator.dataset)
        feedback = None
        print(f'\nROUND {round_num}/{args.rounds}: {len(new)} new triplets, {total} accumulated', flush=True)
        if new:
            a, p, n = map(int, new[0])
            assert not any(benchmark.test_mask[i] for triplet in new for i in triplet)
            print(f'  Anchor: {items[a]["name"]} ({items[a]["label"]}, {items[a]["modality"]})')
            print(f'  Positive: {items[p]["name"]} ({items[p]["label"]}, {items[p]["modality"]})')
            print(f'  Negative: {items[n]["name"]} ({items[n]["label"]}, {items[n]["modality"]})')
            # Compare the SAME model before/after this optimizer update, not raw
            # baseline embeddings vs. model outputs (especially important at round 1).
            adapter.model.eval()
            with torch.no_grad():
                pre = adapter.model(torch.as_tensor(benchmark.embeddings)).cpu().numpy()
            feedback = {'indices': [a, p, n], 'before': distances(pre, (a, p, n), margin)}
        # Train only when at least one triplet has accumulated. Earlier triplets still supply training data in rounds without new feedback
        if total:
            if evaluator.loader is None:
                evaluator.setup_loader()
            losses = adapter.learn(evaluator)
            adapter.predict(benchmark)
        else:
            losses = None
            print('  No valid training triplets yet; keeping initial clusters.')
        # Measure the same example triplet again using the updated embeddings
        if feedback:
            feedback['after'] = distances(adapter.predictions.embeddings, feedback['indices'], margin)
            for key, label in [('ap','Anchor-positive distance'), ('an','Anchor-negative distance'), ('triplet_loss','Example triplet loss')]:
                print(f'  {label}: {feedback["before"][key]:.4f} -> {feedback["after"][key]:.4f}')
        # Log post-round metrics and save the state needed for browser playback
        metrics = state.log_results(adapter.predictions.labels, losses, adapter.predictions.embeddings, benchmark.embeddings)
        snapshots.append(snapshot(benchmark, adapter.predictions.labels, metrics, round_num, len(new), total, feedback))
        if not args.no_pca:
            embedding_history.append(adapter.predictions.embeddings.copy())
        print(f'  Test ARI={metrics["test_ari"]:.4f} | Test pairwise F1={metrics["test_pairwise_f1"]:.4f}', flush=True)

    # Export the visualization bundle, report payload, and per-round metrics CSV
    bundle = state.save_visualization_data(output / 'embeddings', settings)
    data = {'benchmark_id': benchmark_id, 'categories': categories, 'settings': settings, 'dim': benchmark.embeddings.shape[1], 'margin': margin,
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
        # Fit the shared PCA basis after training and add it to the saved report
        try:
            data['round_pca'] = shared_pca(embedding_history)
            save_report()
        except Exception as exc:
            print(f'Round-linked PCA failed: {exc}; core report was still saved.')
        # Optionally run the repo viewer for a separate baseline vs. final plot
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
    # Summarize test performance and show examples that changed to the aligned label
    initial, final = snapshots[0], snapshots[-1]
    fixed = [i for i, x in enumerate(items) if x['test'] and initial['clusters'][i] != x['label'] and final['clusters'][i] == x['label']]
    print('\nOUTPUT: personalized embeddings and updated clusters')
    print(f'Test ARI: {initial["metrics"]["test_ari"]:.4f} -> {final["metrics"]["test_ari"]:.4f}')
    print(f'Held-out items corrected: {len(fixed)}')
    for i in fixed[:5]:
        print(f'  {items[i]["name"]}: {initial["clusters"][i]} -> {final["clusters"][i]} (held out)')
    print(f'\nOpen this report in your browser: {output / "demo.html"}')
    return data

if __name__ == '__main__':
    main()