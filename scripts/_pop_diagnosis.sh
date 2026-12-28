#!/usr/bin/env bash
# Shared task flags. Scoring always uses every cell in each input population.
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
name=$1
shift
run_py src.cli.pop_fm.reconstruction.pop_diagnosis --config "configs/experiments/$name.yaml" "$@"
