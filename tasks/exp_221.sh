#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 WORKERS=${WORKERS:-1}
../scp-fm/.venv/bin/python -m pytest -q tests/test_pair_context.py
exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.exp_221 "$@"
