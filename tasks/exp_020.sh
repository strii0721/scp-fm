#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"

export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
config=configs/experiments/exp_020.yaml
pooled=0
args=()
while (( $# )); do
  case "$1" in
    --full-input) pooled=1; args+=("$1"); shift ;;
    --pooled) pooled=1; shift ;;
    --loss)
      case "${2:-}" in
        mmd) config=configs/experiments/exp_020.yaml ;;
        mk_mmd) config=configs/experiments/exp_020_mk_mmd.yaml ;;
        *) echo "Expected --loss mmd or --loss mk_mmd" >&2; exit 2 ;;
      esac
      shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
if (( pooled )); then
  run_py src.cli.pooled --config "$config" --protocol configs/experiments/exp_020_pool.yaml "${args[@]}"
  exit
fi
run_py src.cli.exp_020 --config "$config" "${args[@]}"
