#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../scripts/_common.sh
source "${REPO_ROOT}/scripts/_common.sh"

run_py src.cli.run_pop_fm_val --config configs/experiments/exp_003.yaml "$@"
