#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=8388608 MALLOC_MMAP_THRESHOLD_=8388608
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-5}
if [[ ${1:-} == score ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.score_206 "${@:2}"; fi
if [[ ${1:-} == all ]]; then
    ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.exp_206
    exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.score_206
fi
exec ../scp-fm/.venv/bin/python -u -m src.cli.scp_fm.exp_206 "$@"
