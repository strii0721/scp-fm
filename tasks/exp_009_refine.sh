#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
run_py src.cli.pop_fm.reconstruction.refine --config configs/experiments/exp_009_refine.yaml "$@"
