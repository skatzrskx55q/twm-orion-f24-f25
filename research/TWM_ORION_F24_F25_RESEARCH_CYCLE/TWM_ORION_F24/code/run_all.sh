#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python code/hybrid.py tests
for suite in mixed_OOD typed_recombination; do
  for seed in 811 812 814; do
    echo "START ${suite} ${seed} $(date -u +%FT%T)"
    python code/hybrid.py exam --seed "$seed" --suite "$suite"
  done
done
python code/hybrid.py report
echo "DONE_ALL $(date -u +%FT%T)"
