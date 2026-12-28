#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
trap '' HUP

# NixOS CUDA shared-library resolution for PyTorch wheels on compute hosts.
if [[ -d "/run/opengl-driver/lib" ]]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib:${NIX_LD_LIBRARY_PATH:-/run/current-system/sw/share/nix-ld/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Follow default uv paths (.venv inside repo root and ~/.cache/uv).
unset UV_PROJECT_ENVIRONMENT UV_CACHE_DIR
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

run_py() {
  local module="$1"
  shift

  local runner=(uv run --no-sync)
  if [[ -n "${SCP_TASK_REQUIREMENTS:-}" ]]; then
    runner+=(--with-requirements "$SCP_TASK_REQUIREMENTS")
  fi
  local daemon_mode=0
  local exp_name=""
  local cfg_path=""
  local fwd_args=()
  local raw_args=("$@")

  local i=0
  while (( i < ${#raw_args[@]} )); do
    local arg="${raw_args[$i]}"
    if [[ "$arg" == "--daemon" ]]; then
      daemon_mode=1
      (( i += 1 ))
      continue
    elif [[ "$arg" == --gpus=* ]]; then
      export CUDA_VISIBLE_DEVICES="${arg#--gpus=}"
    elif [[ "$arg" == "--gpus" && $((i + 1)) -lt ${#raw_args[@]} ]]; then
      export CUDA_VISIBLE_DEVICES="${raw_args[$((i + 1))]}"
    elif [[ "$arg" == --runtime.exp_name=* ]]; then
      exp_name="${arg#--runtime.exp_name=}"
    elif [[ "$arg" == "--config" && $((i + 1)) -lt ${#raw_args[@]} ]]; then
      cfg_path="${raw_args[$((i + 1))]}"
    elif [[ "$arg" == --config=* ]]; then
      cfg_path="${arg#--config=}"
    fi
    fwd_args+=("$arg")
    (( i += 1 ))
  done

  if [[ "$daemon_mode" -eq 1 ]]; then
    if [[ -z "$exp_name" && -n "$cfg_path" && -f "$cfg_path" ]]; then
      exp_name="$(sed -n 's/^[[:space:]]*exp_name:[[:space:]]*//p' "$cfg_path" | tail -n 1 | tr -d "\"' " || true)"
    fi
    exp_name="${exp_name:-default}"
    exp_name="$(printf '%s' "$exp_name" | tr '[:upper:]' '[:lower:]')"
    local log_dir="${REPO_ROOT}/logs/${exp_name}"
    if [[ "$module" == src.cli.pop_fm.run_pop_fm_val ]]; then
      # Multiple hosts share one experiment tree over NFS. An append to the
      # same log can race, even when each individual job is locked.
      mkdir -p "$log_dir/launches"
      local stamp
      stamp="$(date -u +%Y%m%dT%H%M%SZ)"
      log_dir="$(mktemp -d "$log_dir/launches/${stamp}-${HOSTNAME:-node}-XXXXXXXX")"
    else
      mkdir -p "$log_dir"
    fi
    local console_log="${log_dir}/console.log"
    nohup setsid "${runner[@]}" python -m "$module" "${fwd_args[@]}" </dev/null >> "$console_log" 2>&1 &
    local pid=$!
    echo "$pid" > "${log_dir}/run.pid"
    echo "[scp-fm] Started daemon PID=${pid} (exp=${exp_name}), console log: ${console_log}"
  else
    "${runner[@]}" python -m "$module" "${fwd_args[@]}"
  fi
}
