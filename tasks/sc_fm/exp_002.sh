#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../../scripts/_sc_fm.sh" "$(basename "$0" .sh)" "$@"
