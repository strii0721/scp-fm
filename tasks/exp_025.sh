#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
case " $* " in
  *" --stage score "*|*" --stage sampled "*|*" --stage=score "*|*" --stage=sampled "*)
    SCP_TASK_REQUIREMENTS=configs/experiments/exp_025.requirements.txt
    ;;
esac
run_py src.cli.pop_trial --config configs/experiments/exp_025.yaml "$@"
