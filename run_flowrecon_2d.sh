#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

K=50
N=10
BETA=50
RUNS=5
SEED=1234

python main_simu.py \
    --checkpoint checkpoints/ema.30000.pt \
    --data data/test_data.npz \
    --steps "$K" --em-iters "$N" --beta "$BETA" \
    --runs "$RUNS" --seed "$SEED" --out results
