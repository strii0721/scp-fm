#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

run_py src.cli.scp_fm.preprocess_scp_fm --config configs/preprocess/scp_fm_cellgemma.yaml "$@"
