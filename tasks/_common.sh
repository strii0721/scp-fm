#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
trap '' HUP

# NixOS CUDA shared-library resolution for PyTorch wheels on compute hosts.
if [[ -d "/run/opengl-driver/lib" ]]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib:${NIX_LD_LIBRARY_PATH:-/run/current-system/sw/share/nix-ld/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Always use project-local .venv; only keep wheel cache on NVMe /sketch when available.
unset UV_PROJECT_ENVIRONMENT
if [[ -d "/sketch/chenjiahe26" && -w "/sketch/chenjiahe26" ]]; then
  export UV_CACHE_DIR="${UV_CACHE_DIR:-/sketch/chenjiahe26/.cache/uv}"
fi
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

run_py() {
  local module="$1"
  shift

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
    mkdir -p "$log_dir"
    local console_log="${log_dir}/console.log"
    nohup setsid uv run --no-sync python -m "$module" "${fwd_args[@]}" </dev/null >> "$console_log" 2>&1 &
    local pid=$!
    echo "$pid" > "${log_dir}/run.pid"
    echo "[scp-fm] Started daemon PID=${pid} (exp=${exp_name}), console log: ${console_log}"
  else
    uv run --no-sync python -m "$module" "${fwd_args[@]}"
  fi
}
