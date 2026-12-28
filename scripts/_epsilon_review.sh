#!/usr/bin/env bash
# Each branch selects only its own frozen protocol and original requirements.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=4
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-4}"
config="configs/experiments/$1.yaml"
requirements="configs/experiments/$1.requirements.txt"
shift
if [[ -f "$requirements" ]]; then SCP_TASK_REQUIREMENTS="$requirements"; fi
run_py src.cli.pop_fm.epsilon.review_epsilon --config "$config" "$@"
