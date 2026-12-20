#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../tasks/exp_002.sh" --prepare "$@"
