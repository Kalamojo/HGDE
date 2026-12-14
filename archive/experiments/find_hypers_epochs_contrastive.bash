#!/bin/bash

lrl1=("0.00001,0.00005,8192,0.0" "0.00001,0.00005,8192,0.1" "0.00001,0.00005,8192,0.2")
epoch=(2 5 10 20)

n=1
mkdir -p hyper_results
for ep in "${epoch[@]}"; do
    for quad in "${lrl1[@]}"; do
        IFS=',' read -r lr l1 hs dr <<< "$quad"
        python3 run_benchmarks.py --model contrastive --eval contrastive --lr "$lr" --epochs "$ep" --hidden_size "$hs" --dropout "$dr" --batch_size 16 --l1_reg "$l1" --save_file "experiments/hyper_results/run_epochs${n}.json" --rounds 20
        ((n++))
    done
done