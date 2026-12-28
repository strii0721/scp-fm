#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:-} == fit ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.exp_096; fi
if [[ ${1:-} == score ]]; then exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.score_096; fi
exec ../scp-fm/.venv/bin/python -u -m src.cli.pop_fm.h1
