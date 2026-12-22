#!/usr/bin/env bash
set -euo pipefail
environment="$(printenv UV_PROJECT_ENVIRONMENT || true)"
source "$(dirname "$0")/../scripts/_common.sh"
if [[ -n "$environment" ]]; then
  export UV_PROJECT_ENVIRONMENT="$environment"
fi
exec uv run --no-sync python -m src.cli.refine_001 "$@"
