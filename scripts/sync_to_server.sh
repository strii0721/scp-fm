#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-sichuan-host}"
REMOTE_DIR="${2:-/home/chenjiahe26/Projects/scp-fm}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rsync -avz --delete \
  --exclude '.venv/' \
  --exclude '.git/' \
  --exclude 'outputs/*' \
  --exclude 'logs/*' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  "${REPO_ROOT}/" "${HOST}:${REMOTE_DIR}/"
