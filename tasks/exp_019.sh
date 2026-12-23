#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"

# Add scDFM's scoring dependencies without changing the shared Pop-FM venv.
SCP_TASK_REQUIREMENTS=configs/experiments/exp_019.requirements.txt
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
run_py src.cli.exp_019 --config configs/experiments/exp_019.yaml "$@"
