#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUMPY_MADVISE_HUGEPAGE=0
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-3}
../scp-fm/.venv/bin/python -m pytest -q tests/test_coverage.py tests/test_wide_basis.py tests/test_mixed.py
exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.exp_262 "$@"
