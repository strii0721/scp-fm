#!/usr/bin/env bash
# One worker per listed GPU. Run all 5 x 3 fits before test prediction.
set -euo pipefail
cd "$(dirname "$0")/../.."
project="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
gpus=0
jobs=all
stage=all
while (($#)); do
    case "$1" in
        --project) project=$(realpath "$2"); shift 2 ;;
        --gpus) gpus=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --stage) stage=$2; shift 2 ;;
        *) echo "Usage: $0 [--gpus 0,1] [--stage prepare|train|predict|score|summary|all] [--jobs 1:17,2:43] [--project PATH]" >&2; exit 2 ;;
    esac
done
[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
IFS=, read -ra devices <<<"$gpus"
[[ $(printf '%s\n' "${devices[@]}" | sort -u | wc -l) == ${#devices[@]} ]] || exit 2
if [[ "$stage" == all && "$jobs" != all ]]; then echo "Partial jobs require an explicit stage" >&2; exit 2; fi
export PATH="$HOME/.local/bin:$PATH"
if [[ -d /run/opengl-driver/lib ]]; then
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${LD_LIBRARY_PATH:-}"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
logs="$project/logs/scp_fm/exp_001"
mkdir -p "$logs"
cmd=(uv run --frozen python -m src.cli.scp_fm.exp_001 --project "$project")
run_stage() {
    local which=$1 index gpu pid failed=0
    local -a pids=()
    case "$which" in
        prepare|summary)
            "${cmd[@]}" --stage "$which" 2>&1 | tee -a "$logs/$which.log" ;;
        train|predict|score)
            for index in "${!devices[@]}"; do
                gpu=${devices[index]}
                CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" --stage "$which" --worker "$index" \
                    --workers "${#devices[@]}" --jobs "$jobs" >>"$logs/${which}_$(hostname)_${gpu}.log" 2>&1 &
                pids+=($!)
            done
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            return "$failed" ;;
        *) echo "Unknown stage $which" >&2; return 2 ;;
    esac
}
if [[ "$stage" == all ]]; then
    for s in prepare train predict score summary; do run_stage "$s"; done
else
    run_stage "$stage"
fi
