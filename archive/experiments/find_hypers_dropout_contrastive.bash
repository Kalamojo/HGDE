#!/bin/bash

lrl1=("0.00005,0.00001,1024" "0.00001,0.00005,8192" "0.00001,0.00005,1024")
dropout=(0.0 0.1 0.2 0.5)

n=1
mkdir -p hyper_results
for dr in "${dropout[@]}"; do
    for trip in "${lrl1[@]}"; do
        IFS=',' read -r lr l1 hs <<< "$trip"
        python3 run_benchmarks.py --model contrastive --eval contrastive --lr "$lr" --epochs 10 --hidden_size "$hs" --dropout "$dr" --batch_size 16 --l1_reg "$l1" --save_file "experiments/hyper_results/run_dropout${n}.json" --rounds 20
        ((n++))
    done
done