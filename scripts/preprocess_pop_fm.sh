#!/usr/bin/env bash
set -euo pipefail
exp="${1:?Usage: scripts/preprocess_pop_fm.sh exp_001|exp_002 [--cache PATH]}"
[[ "$exp" == exp_001 || "$exp" == exp_002 ]] || exit 2
shift
exec bash "$(dirname "$0")/../tasks/$exp.sh" --prepare "$@"
