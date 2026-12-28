#!/usr/bin/env bash
set -euo pipefail
# Historical tasks retain their own input format when explicitly named.
if [[ "${1:-}" =~ ^exp_00[1-4]$ ]]; then
  echo "Explicit experiment IDs use historical splits. Omit the ID for the shared train/test dataset." >&2
  exp="$1"
  shift
  exec bash "$(dirname "$0")/../tasks/$exp.sh" --prepare "$@"
fi
environment="$(printenv UV_PROJECT_ENVIRONMENT || true)"
source "$(dirname "$0")/_common.sh"
if [[ -n "$environment" ]]; then
  export UV_PROJECT_ENVIRONMENT="$environment"
fi
run_py src.cli.pop_fm.data.pop_dataset "$@"
