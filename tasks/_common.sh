#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:$PATH"

# NixOS CUDA shared-library resolution for PyTorch wheels on compute hosts.
if [[ -d "/run/opengl-driver/lib" ]]; then
  export LD_LIBRARY_PATH="/run/opengl-driver/lib:${NIX_LD_LIBRARY_PATH:-/run/current-system/sw/share/nix-ld/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Prefer local NVMe virtualenv & cache on remote compute hosts when /sketch is available.
if [[ -d "/sketch/chenjiahe26" && -w "/sketch/chenjiahe26" ]]; then
  export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/sketch/chenjiahe26/.venvs/scp-fm}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-/sketch/chenjiahe26/.cache/uv}"
fi
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

# Extract optional --gpus=<id> or --gpus <id> so CUDA only initializes the requested device.
EXTRA_ARGS=("$@")
for ((i=0; i<${#EXTRA_ARGS[@]}; i++)); do
  arg="${EXTRA_ARGS[$i]}"
  if [[ "$arg" == --gpus=* ]]; then
    export CUDA_VISIBLE_DEVICES="${arg#--gpus=}"
  elif [[ "$arg" == "--gpus" && $((i + 1)) -lt ${#EXTRA_ARGS[@]} ]]; then
    export CUDA_VISIBLE_DEVICES="${EXTRA_ARGS[$((i + 1))]}"
  fi
done

run_py() {
  local module="$1"
  shift
  uv run --no-sync python -m "$module" "$@"
}
