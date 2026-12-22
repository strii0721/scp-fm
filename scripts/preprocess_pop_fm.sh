#!/usr/bin/env bash
set -euo pipefail
exp="${1:?Usage: scripts/preprocess_pop_fm.sh exp_001|exp_002|exp_003|exp_004|exp_010 [--cache PATH]}"
[[ "$exp" =~ ^exp_0(0[1-4]|10)$ ]] || exit 2
shift
exec bash "$(dirname "$0")/../tasks/$exp.sh" --prepare "$@"
