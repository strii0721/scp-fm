#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export POP_RUN="${POP_RUN:-$PWD/../scp-fm}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1
P="${POP_PYTHON:-$POP_RUN/.venv/bin/python}"
case "${1:-train}" in
  check) exec "$P" -m pytest -q tests/test_exp_269.py tests/test_exp_269_metrics.py ;;
  train) if [[ $# -gt 0 ]]; then shift; fi; exec "$P" -u -m src.cli.pop_fm.exp_269 "$@" ;;
  validate) shift; exec "$P" -u -m src.cli.pop_fm.score_269 "$@" ;;
  *) echo "use check, train or validate" >&2; exit 1 ;;
esac
