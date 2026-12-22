#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$(dirname "$0")/../scripts/_common.sh"
run_py src.cli.replay --config configs/experiments/exp_011.yaml "$@"
