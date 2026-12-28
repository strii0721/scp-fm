#!/usr/bin/env bash
set -euo pipefail
environment="$(printenv UV_PROJECT_ENVIRONMENT || true)"
source "$(dirname "$0")/_common.sh"
if [[ -n "$environment" ]]; then
  export UV_PROJECT_ENVIRONMENT="$environment"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_py src.cli.pop_fm.data.pop_shared "$@"
