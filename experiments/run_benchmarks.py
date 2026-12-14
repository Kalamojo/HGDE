import sys
from pathlib import Path

import random
import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path.append(str(repo_root))

import src.utils.data.benchmarks as benchmarks
import src.utils.state as states
import src.utils.clusterings as clusterings
import src.utils.eval as evals
import src.utils.adapters as adapters
import json
import argparse

from src.utils.graphs import build_knn_graph

'''
    Description:
        This file is design to run every benchmark from the command line with the given options and save the results.
        description of the options are detailed in the main function
    
    Example Usage:
        python3 experiments/run_benchmarks.py --model contrastive --eval contrastive --lr 0.0001 --save_file results/benchmark_results/contrastive_run.json --rounds 20
'''

'''
    makes the string to save in the file
'''
def make_string(metrics, best_metrics, best_iteration, history, args, description='"none"'):
    the_string = '{"test": ' + json.dumps(vars(args), default=str) + ',\n"description": ' + description + ',\n"final_metrics": ' + json.dumps(metrics) + ',\n"best_metrics": ' + json.dumps(best_metrics) + ',\n"best_iteration": ' + json.dumps(best_iteration) + ',\n"history": ' + json.dumps(history) + '}\n'
    return the_string

'''
    makes clusterer used in the benchmark
'''
def make_clusterer(args, k):
    # k = this benchmark's number of classes (None = not fixed). default: k-means when k is known, else HDBSCAN
    choice = args.clusterer or ('kmeans' if k else 'hdbscan')
    if choice == 'hdbscan':
        return clusterings.HDBSCANClusterer()
    if not (args.k or k):
        raise SystemExit('--clusterer kmeans needs --k for this benchmark')
    return clusterings.KMeansClusterer(args.k or k, random_state=0)

'''
    makes the parts of the model based on the given arguments
'''
def make_parts(args, benchmark_data: benchmarks.Benchmark, k):
    # a new eval and adapter (fresh model, optimizer and data loader), so no benchmark trains on an earlier one's state
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.model == 'contrastive':
        clusterer = make_clusterer(args, k)
        adapter = adapters.JohnAdapter(clusterer, epochs=args.epochs, learning_rate=args.lr, embeddings=benchmark_data.embeddings, hidden_size=args.hidden_size, dropout=args.dropout, l1_reg=args.l1_reg, verbose=args.verbose)
    elif args.model == 'triplet':
        clusterer = make_clusterer(args, k)
        adapter = adapters.JayAdapter(clusterer, epochs=args.epochs, learning_rate=args.lr, embeddings=benchmark_data.embeddings, hidden_size=args.hidden_size, scaling_factor=args.scaling_factor, verbose=args.verbose)
    elif args.model == 'projection':
        clusterer = make_clusterer(args, k)
        adapter = adapters.ProjectionAdapter(clusterer, epochs=args.epochs, learning_rate=args.lr, embeddings=benchmark_data.embeddings, hidden_size=args.hidden_size, dropout=args.dropout, l1_reg=args.l1_reg, verbose=args.verbose)
    elif args.model == 'classifier':
        adapter = adapters.SupervisedClassifierAdapter(verbose=args.verbose)
    elif args.model == 'feedback_classifier':
        clusterer = make_clusterer(args, k)
        adapter = adapters.PairwiseClassifierAdapter(clusterer, verbose=args.verbose)
    elif args.model == 'gnn':
        clusterer = make_clusterer(args, k)
        # Build the k-NN graph from the embeddings
        knn_graph = build_knn_graph(benchmark_data.embeddings, k=args.graph_k)
        adapter = adapters.GNNAdapter(clusterer, epochs=args.epochs, learning_rate=args.lr, embeddings=benchmark_data.embeddings, edge_index=knn_graph.edge_index, hidden_size=args.hidden_size, scaling_factor=args.scaling_factor, verbose=args.verbose)
    elif args.model == 'sae':
        clusterer = make_clusterer(args, k)
        adapter = adapters.SAEAdapter(clusterer, epochs=args.epochs, learning_rate=args.lr, embeddings=benchmark_data.embeddings, hidden_size=args.hidden_size, key_features_size=args.key_features_size, verbose=args.verbose)
    else:
        raise SystemExit('unrecognized model; choose contrastive, triplet, projection, classifier, feedback_classifier, gnn or sae')

    if args.eval == 'contrastive':
        eval = evals.ContrastiveEval(batch_size=args.batch_size,
                                     normalize_embeddings=args.normalize_embeddings,
                                     margin=args.margin, seed=args.seed)
    elif args.eval == 'triplet':
        eval = evals.TripletEval(batch_size=args.batch_size, 
                                 margin=args.margin,
                                 preservation_weight=args.preservation_weight,
                                 triplets_per_round=args.triplets_per_round,
                                 normalize_embeddings=args.normalize_embeddings, seed=args.seed)
    elif args.eval == 'projection':
        eval = evals.ContrastiveProjectionEval(batch_size=args.batch_size,
                                               normalize_embeddings=args.normalize_embeddings,
                                               margin=args.margin, seed=args.seed)
    else:
        raise SystemExit('unrecognized eval; choose contrastive, triplet, or projection')
    return eval, adapter

'''
    runs pokemon color related benchmarks
'''
def pokemon_color_benchmark(args, rounds, colors, vector):
    db_path = repo_root / "data" / "pokemon_db"
    benchmark_data = benchmarks.PokemonBenchmark(db_path,vector,'color',0.20,categories=colors,seed=args.seed)
    eval, adapter = make_parts(args, benchmark_data, len(colors) if colors else None)
    benchmark = states.ClusterState(benchmark_data,eval,adapter,args.verbose)
    metrics, best_metrics, best_iteration = benchmark.full_recluster(rounds)
    save_visualization_bundle(args, benchmark)
    return metrics, best_metrics, best_iteration, benchmark.history   # history: every round's metrics

'''
    runs pokemon color related benchmarks with multimodal vectors
'''
def pokemon_color_mixed_benchmark(args, rounds, colors, vector_list):
    db_path = repo_root / "data" / "pokemon_db"
    benchmark_data = benchmarks.PokemonMixedBenchmark(db_path,vector_list,'color',0.20,categories=colors,seed=args.seed)
    eval, adapter = make_parts(args, benchmark_data, len(colors) if colors else None)
    benchmark = states.ClusterState(benchmark_data,eval,adapter,args.verbose)
    metrics, best_metrics, best_iteration = benchmark.full_recluster(rounds)
    save_visualization_bundle(args, benchmark)
    return metrics, best_metrics, best_iteration, benchmark.history   # history: every round's metrics

'''
    runs pokemon non-color related benchmarks
'''
def pokemon_benchmark(args, rounds, labels, vector):
    db_path = repo_root / "data" / "pokemon_db"
    benchmark_data = benchmarks.PokemonBenchmark(db_path,vector,labels,0.20,seed=args.seed)
    eval, adapter = make_parts(args, benchmark_data, len(benchmark_data.unique_labels))
    benchmark = states.ClusterState(benchmark_data,eval,adapter,args.verbose)
    metrics, best_metrics, best_iteration = benchmark.full_recluster(rounds)
    save_visualization_bundle(args, benchmark)
    return metrics, best_metrics, best_iteration, benchmark.history   # history: every round's metric

'''
    runs pokemon non-color related benchmarks with multimodal vectors
'''
def pokemon_mixed_benchmark(args, rounds, labels, vector_list):
    db_path = repo_root / "data" / "pokemon_db"
    benchmark_data = benchmarks.PokemonMixedBenchmark(db_path,vector_list,labels,0.20,seed=args.seed)
    eval, adapter = make_parts(args, benchmark_data, len(benchmark_data.unique_labels))
    benchmark = states.ClusterState(benchmark_data,eval,adapter,args.verbose)
    metrics, best_metrics, best_iteration = benchmark.full_recluster(rounds)
    save_visualization_bundle(args, benchmark)
    return metrics, best_metrics, best_iteration, benchmark.history   # history: every round's metric

'''
    runs celeba benchmarks
'''
def celeba_benchmark(args, rounds, label):
    db_path = repo_root / "data" / "celeba_db"
    benchmark_data = benchmarks.CelebaBenchmark(db_path,'vector',label,0.20,seed=args.seed)
    eval, adapter = make_parts(args, benchmark_data, 2)
    benchmark = states.ClusterState(benchmark_data,eval,adapter,args.verbose)
    metrics, best_metrics, best_iteration = benchmark.full_recluster(rounds)
    save_visualization_bundle(args, benchmark)
    return metrics, best_metrics, best_iteration, benchmark.history   # history: every round's metrics

'''
    saves the string after each benchmark in case of crashes
'''
def save(save_file, the_string):
    # writes every benchmark finished so far (trailing , replaced by }), so stopping mid-run keeps them
    save_file.write_text(the_string[:-2] + '}', encoding='utf-8')

'''
    saves all the necessary data for the visualize_embeddings_using_pca.py if the folder was specified
'''
def save_visualization_bundle(args, benchmark):
    if args.visualization_dir is None:
        return
    output_dir = Path(args.visualization_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    bundle = benchmark.save_visualization_data(output_dir, vars(args))
    print(f"Saved visualization data to {bundle}")

'''
    runs the benchmarks with the given arguments, description of each benchmark is provided
'''
def main(rounds, save_file, args):
    save_file = Path(save_file)
    if not save_file.is_absolute():
        save_file = repo_root / save_file
    save_file.parent.mkdir(parents=True, exist_ok=True)

    the_string = '{ '
    metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, ['red','blue'], 'image_vector')
    the_string += '"benchmark1": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image vector clustering by red and blue"') + ',\n'
    save(save_file, the_string)
    if args.benchmark1_only:
        return
    metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, ['red','blue'], 'text_vector')
    the_string += '"benchmark2": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs text vector clustering by red and blue"') + ',\n'
    save(save_file, the_string)
    metrics, best_metrics, best_iteration, history = pokemon_color_mixed_benchmark(args, rounds, ['red','blue'], ['image_vector','text_vector'])
    the_string += '"benchmark3": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image and text vector clustering by red and blue"') + ',\n'
    save(save_file, the_string)
    metrics, best_metrics, best_iteration, history = pokemon_benchmark(args, rounds, 'primary_type', 'image_vector')
    the_string += '"benchmark4": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image vector clustering by primary type"') + ',\n'
    save(save_file, the_string)
    metrics, best_metrics, best_iteration, history = pokemon_benchmark(args, rounds, 'is_baby', 'image_vector')
    the_string += '"benchmark5": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image vector clustering by baby pokemon"') + ',\n'
    save(save_file, the_string)
    if not args.simple: # the following are not run when using the simple benchmarks for time
        metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, ['red','blue','green','brown'], 'image_vector')
        the_string += '"benchmark6": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image vector clustering by red, blue, green, and brown pokemon"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, None, 'image_vector')
        the_string += '"benchmark7": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image vector clustering by all colors"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, ['red','blue','green','brown'], 'text_vector')
        the_string += '"benchmark8": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs text vector clustering by red, blue, green, and brown pokemon"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_color_benchmark(args, rounds, None, 'text_vector')
        the_string += '"benchmark9": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs text vector and clusters by all colors"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_color_mixed_benchmark(args, rounds, ['red','blue','green','brown'], ['image_vector','text_vector'])
        the_string += '"benchmark10": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image and text vector clustering by red, blue, green, and brown pokemon"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_color_mixed_benchmark(args, rounds, None, ['image_vector','text_vector'])
        the_string += '"benchmark11": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image and text vector and clusters by all colors"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_benchmark(args, rounds, 'primary_type', 'text_vector')
        the_string += '"benchmark12": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs text vector clustering by primary type"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_mixed_benchmark(args, rounds, 'primary_type', ['image_vector','text_vector'])
        the_string += '"benchmark13": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image and text vector clustering by primary type"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_benchmark(args, rounds, 'is_baby', 'text_vector')
        the_string += '"benchmark14": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs text vector clustering by baby pokemon"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = pokemon_mixed_benchmark(args, rounds, 'is_baby', ['image_vector','text_vector'])
        the_string += '"benchmark15": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs image and text vector clustering by baby pokemon"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = celeba_benchmark(args, rounds, 'Chubby')
        the_string += '"benchmark16": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs celeba dataset and clusters by chubby"') + ',\n'
        save(save_file, the_string)
        metrics, best_metrics, best_iteration, history = celeba_benchmark(args, rounds, 'Black_Hair')
        the_string += '"benchmark17": ' + make_string(metrics, best_metrics, best_iteration, history, args, description='"runs celeba dataset and clusters by black hair"') + ',\n'
        save(save_file, the_string)

# Default values of hyperparameters were chosen based off the results from multiple sweep tests from JayNet (results are in results/triplet_hyperparameters and results/triplet_sweep)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=["contrastive", "triplet", "projection", "classifier", "feedback_classifier", "gnn", "sae"],
                        help="contrastive = user-weighted contrastive learning method; triplet = triplet learning method; projection = projection contrastive learning method; classifier = supervised NN baseline; feedback_classifier = pairwise NN baseline")
    parser.add_argument("--eval", required=True, choices=["contrastive", "triplet", "projection"],
                        help="feedback format: contrastive pairs, triplets, or projection pairs")
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10, help="the number of user corrections before stopping")
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1, help="used only in contrastive and projection")
    parser.add_argument("--scaling_factor", type=float, default=0.05, help="scales the residual update for triplet and GNN models")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--l1_reg", type=float, default=0.0001, help="used only in contrastive and projection")
    parser.add_argument("--preservation_weight", type=float, default=0.5, help="only used in triplet")
    parser.add_argument("--save_file", required=True, help="The output file to save")
    parser.add_argument("--visualization_dir", type=Path, default=None,
                        help="Optional directory for aligned baseline/final embeddings and assignments, one bundle per benchmark")
    parser.add_argument("--simple", action='store_true', help="runs only some benchmarks to save time")
    parser.add_argument("--benchmark1_only", action='store_true', help="runs only benchmark1 (image vector, red and blue)")
    parser.add_argument("--clusterer", choices=['hdbscan', 'kmeans'], default=None, help="default: kmeans for benchmarks with a fixed number of classes (e.g. red/blue: k=2), else hdbscan")
    parser.add_argument("--k", type=int, default=None, help="override k for kmeans (default: the benchmark's number of classes)")
    parser.add_argument("--verbose", action='store_true', help="prints epoch progress")
    parser.add_argument("--margin", type=float, default=0.2, help="the margin in the learning evals ")
    parser.add_argument("--triplets_per_round", type=int, default=64)
    parser.add_argument("--normalize_embeddings", action='store_true')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph_k", type=int, default=10, help="number of nearest neighbors used to build the GNN graph")
    parser.add_argument("--key_features_size", type=int, default=128, help="dimension size of key features encoding for the SAE method")
    args = parser.parse_args()
    main(args.rounds, args.save_file, args)
