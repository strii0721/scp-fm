#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export NUMPY_MADVISE_HUGEPAGE=0
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-5}
../scp-fm/.venv/bin/python -m pytest -q tests/test_population_model.py
if [[ ${1:-} == all ]]; then
    ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.exp_235
    exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.score_235
fi
if [[ ${1:-} == score ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.score_235 "${@:2}"; fi
exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.exp_235 "$@"
