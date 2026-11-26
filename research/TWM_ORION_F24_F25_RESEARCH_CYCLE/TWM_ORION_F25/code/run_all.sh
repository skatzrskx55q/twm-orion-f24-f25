#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 811 812 814; do
    echo "START F25 ${seed} $(date -u +%FT%T)"
    python code/hybrid_f25.py exam --seed "$seed"
done
python code/hybrid_f25.py report
echo "F25 DONE ALL $(date -u +%FT%T)"
