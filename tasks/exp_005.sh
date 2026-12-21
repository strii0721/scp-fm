#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../scripts/_common.sh"
run_py src.cli.run_pop_fm_val --config configs/experiments/exp_005.yaml "$@"
