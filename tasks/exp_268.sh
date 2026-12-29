#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export PYTHONDONTWRITEBYTECODE=1
export POP_RUN="${POP_RUN:-$PWD/../scp-fm}"
P="${POP_PYTHON:-$POP_RUN/.venv/bin/python}"
"$P" -m pytest -p no:cacheprovider -q tests/test_exp_268.py
exec "$P" -u -m src.cli.pop_fm.exp_268 "$@"
