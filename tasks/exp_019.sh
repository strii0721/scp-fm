#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"

# Add scDFM's scoring dependencies without changing the shared Pop-FM venv.
SCP_TASK_REQUIREMENTS=configs/experiments/exp_019.requirements.txt
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
config=configs/experiments/exp_019.yaml
module=src.cli.benchmarks.exp_019
args=()
while (( $# )); do
  case "$1" in
    --full-input) module=src.cli.benchmarks.exp_019_full; shift ;;
    --stage|--stage=*)
      stage="${1#--stage=}"
      if [[ "$1" == --stage ]]; then
        stage="${2:?Missing --stage value}"
        shift
      fi
      # Exporting an existing model's predictions needs no scoring packages.
      if [[ "$stage" == infer ]]; then SCP_TASK_REQUIREMENTS=""; fi
      args+=(--stage "$stage")
      shift ;;
    --loss)
      case "${2:-}" in
        mmd) config=configs/experiments/exp_019.yaml ;;
        mk_mmd) config=configs/experiments/exp_019_mk_mmd.yaml ;;
        *) echo "Expected --loss mmd or --loss mk_mmd" >&2; exit 2 ;;
      esac
      shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
if [[ "$module" == src.cli.benchmarks.exp_019_full && "$config" != configs/experiments/exp_019_mk_mmd.yaml ]]; then
  echo "--full-input requires --loss mk_mmd" >&2
  exit 2
fi
run_py "$module" --config "$config" "${args[@]}"
