#!/bin/bash

seeds=(2 3 4 5)
n=1
mkdir -p results/final_results/contrastive_runs

for seed in "${seeds[@]}"; do
    python3 experiments/run_benchmarks.py --model contrastive --eval contrastive --lr 0.00001 --epochs 10 --hidden_size 8192 --dropout 0.2 --batch_size 32 --l1_reg 0.00005 --normalize_embeddings --margin 2.0 --save_file "results/final_results/contrastive_runs/run${n}.json" --rounds 50 --seed "$seed" --visualization_dir "results/final_vis/contrastive_runs${n}"
    ((n++))
done