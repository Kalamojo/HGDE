#!/bin/bash

lrl1=("0.00005,0.00005" "0.0001,0.001" "0.0001,0.00001" "0.00005,0.00001")
hidden_size=(512 1024 2048 4096 8192)

n=1
mkdir -p hyper_results
for hs in "${hidden_size[@]}"; do
    for pair in "${lrl1[@]}"; do
        IFS=',' read -r lr l1 <<< "$pair"
        python3 run_benchmarks.py --model contrastive --eval contrastive --lr "$lr" --epochs 10 --hidden_size "$hs" --dropout 0.0 --batch_size 16 --l1_reg "$l1" --save_file "experiments/hyper_results/run_hidden_size${n}.json" --rounds 20
        ((n++))
    done
done