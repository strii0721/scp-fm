#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

run_py src.cli.run_exp_001 --config configs/experiments/exp_001_pop_fm_val.yaml "$@"
