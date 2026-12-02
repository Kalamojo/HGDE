#!/bin/bash

lrl1=("0.00001,0.00005,8192,0.2,10" "0.00001,0.00005,8192,0.2,20" "0.00001,0.00005,8192,0.0,5")
batch=(16 32 64 128 256)

n=1
mkdir -p hyper_results
for bat in "${batch[@]}"; do
    for quint in "${lrl1[@]}"; do
        IFS=',' read -r lr l1 hs dr ep <<< "$quint"
        python3 run_benchmarks.py --model contrastive --eval contrastive --lr "$lr" --epochs "$ep" --hidden_size "$hs" --dropout "$dr" --batch_size "$bat" --l1_reg "$l1" --save_file "experiments/hyper_results/run_batch${n}.json" --rounds 20
        ((n++))
    done
done