#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:-} == diagnostic ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.score_117 diagnostic; fi
if [[ ${1:-} == score ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.score_117; fi
exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.exp_117
