#!/usr/bin/env bash
# Invoke from the development machine after pushing dev. No rsync of the source tree.
set -euo pipefail
host="${1:?Usage: scripts/sync_to_server.sh NAME-host}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*-host$ ]] || exit 2
cd "$(dirname "$0")/.."
[[ "$(git branch --show-current)" == dev ]]
expected="$(git rev-parse HEAD)"
ssh -T -o BatchMode=yes -o ConnectTimeout=12 "$host" "bash -s -- $expected" <<'REMOTE'
set -euo pipefail
cd "$HOME/Projects/scp-fm"
[[ "$(git branch --show-current)" == dev && -z "$(git status --porcelain)" ]]
GIT_TERMINAL_PROMPT=0 git -c http.version=HTTP/1.1 pull --ff-only origin dev
[[ "$(git rev-parse HEAD)" == "$1" ]]
source scripts/_common.sh
uv sync --locked
git log -1 --oneline
REMOTE
