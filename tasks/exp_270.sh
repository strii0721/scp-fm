#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export POP_RUN="${POP_RUN:-$PWD/../scp-fm}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1
P="${POP_PYTHON:-$POP_RUN/.venv/bin/python}"
if [ "${1:-check}" = "check" ]; then
  exec "$P" -m pytest -q tests/test_exp_268.py tests/test_exp_269*.py tests/test_exp_270*.py
fi
exec "$P" -u -m src.cli.pop_fm.exp_270 "$@"
