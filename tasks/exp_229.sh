#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUMPY_MADVISE_HUGEPAGE=0
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-5}
../scp-fm/.venv/bin/python -m pytest -q tests/test_mixed.py tests/test_coverage.py tests/test_psi.py tests/test_mean_row_space.py tests/test_omega_metric.py
exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.exp_229 "$@"
