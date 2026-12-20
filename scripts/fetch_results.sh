#!/usr/bin/env bash
# Copy run artifacts, never delete local output or bring back the expression cache.
set -euo pipefail
host="${1:?Usage: scripts/fetch_results.sh NAME-host exp_NNN [--verify|--finished-only]}"
exp="${2:?Select an experiment, e.g. exp_001}"
mode="${3:-}"
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*-host$ && "$exp" =~ ^exp_[0-9]{3}$ ]] || exit 2
[[ -z "$mode" || "$mode" == --finished-only || "$mode" == --verify ]] || exit 2
cd "$(dirname "$0")/.."
opts=(--timeout=240 --exclude=.lock --exclude=resume.pt --exclude='*.tmp' --exclude=.rsync-partial
      -e 'ssh -o BatchMode=yes -o ConnectTimeout=15')
if [[ "$mode" == --finished-only ]]; then
    # Snapshot final markers first: a concurrently updated best.pt can go stale on NFS.
    names="$(ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$host" "bash -s -- $exp" <<'REMOTE'
set -eu
cd "$HOME/Projects/scp-fm/outputs/$1"
for file in runs/*/done.json; do
    if [[ -f "$file" ]]; then basename "$(dirname "$file")"; fi
done
REMOTE
)"
    while read -r name; do
        [[ -n "$name" ]] || continue
        [[ "$name" =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
        opts+=("--include=/runs/$name/***" "--include=/runs/$name.log")
    done <<< "$names"
    opts+=("--exclude=/runs/*" "--exclude=/training_*")
fi
for part in logs outputs; do
    dest="$part/$exp/"
    mkdir -p "$dest"
    src="$host:Projects/scp-fm/$dest"
    rsync -a --partial --partial-dir=.rsync-partial --info=stats1 "${opts[@]}" "$src" "$dest"
    if [[ "$mode" == --verify ]]; then
        diff="$(rsync -rcn --itemize-changes "${opts[@]}" "$src" "$dest")"
        if [[ -n "$diff" ]]; then
            printf 'Incomplete transfer\n%s\n' "$diff" >&2
            exit 1
        fi
        echo "Verified $dest"
    fi
done
