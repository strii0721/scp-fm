#!/usr/bin/env bash
# Pop-FM only. Example: tasks/exp_079.sh --stage train --jobs full:17,fixed:43 --gpus 2,5
set -euo pipefail
cd "$(dirname "$0")/.."
project="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
stage=all
jobs=all
gpus=0
cpu=()
while (($#)); do
  case "$1" in
    --project) project=$(realpath "$2"); shift 2 ;;
    --gpus) gpus=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --cpu-workers) cpu=(--cpu-workers "$2"); shift 2 ;;
    --stage) stage=$2; shift 2 ;;
    *) echo "Usage: $0 [--stage prepare|train|reference|score|summary|all] [--gpus 0,1] [--jobs full:17,product:43] [--cpu-workers N] [--project PATH]" >&2; exit 2 ;;
  esac
done
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
IFS=, read -ra devices <<<"$gpus"
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) == ${#devices[@]} ]] || exit 2
if [[ "$stage" == all && "$jobs" != all ]]; then echo "Use a separate stage for a subset" >&2; exit 2; fi
export PATH="$HOME/.local/bin:$PATH"
if [[ -d /run/opengl-driver/lib ]]; then export LD_LIBRARY_PATH="/run/opengl-driver/lib:${LD_LIBRARY_PATH:-}"; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
logs="$project/logs/exp_079"
mkdir -p "$logs"
cmd=(uv run --frozen --no-sync python -m src.cli.pop_fm.encoder.exp_079 --project "$project")
run_stage() {
    local which=$1 index gpu pid failed=0
    local -a pids=()
    case "$which" in
        prepare|reference|summary)
            "${cmd[@]}" --stage "$which" "${cpu[@]}" 2>&1 | tee -a "$logs/${which}_$(hostname).log" ;;
        train|score)
            for index in "${!devices[@]}"; do
                gpu=${devices[index]}
                CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" --stage "$which" --worker "$index" \
                    --workers "${#devices[@]}" --jobs "$jobs" >>"$logs/${which}_$(hostname)_${gpu}.log" 2>&1 &
                pids+=($!)
            done
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            return "$failed" ;;
        *) echo "Invalid stage: $which" >&2; exit 2 ;;
    esac
}
if [[ "$stage" == all ]]; then
    for name in prepare train reference score summary; do run_stage "$name"; done
else
    run_stage "$stage"
fi
