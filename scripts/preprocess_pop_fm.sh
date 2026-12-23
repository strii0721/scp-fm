#!/usr/bin/env bash
set -euo pipefail
# Historical tasks retain their own input format when explicitly named.
if [[ "${1:-}" =~ ^exp_00[1-4]$ ]]; then
  exp="$1"
  shift
  exec bash "$(dirname "$0")/../tasks/$exp.sh" --prepare "$@"
fi
source "$(dirname "$0")/_common.sh"
run_py src.cli.pop_dataset "$@"
