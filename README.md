# SCP-FM: Secant Calibrated Population Flow Matching

Codebase for **Secant Calibrated Population Flow Matching (SCP-FM)** and **Pop-FM** validation experiments.

## Directory Structure
- `configs/`: YAML configurations with `_base_` inheritance (`base/`, `preprocess/`, `experiments/`).
- `src/preprocess/`: Streaming HDF5-to-memmap normalization (`CP10K + log1p`) and gene alignment.
- `src/data/`: Memory-mapped disjoint population-set and single-cell datasets.
- `src/nn/`: `PopulationEncoder`, `ConditionalFlowDecoder`, `PopAutoencoder`, and baselines.
- `src/evaluation/`: Label-free population fidelity metrics and Experiment 1/2 runners.
- `src/cli/`: Modular CLI entrypoints (`preprocess`, `train_pop_ae`, `eval_pop_fm`, `run_pop_fm_val`).
- `scripts/`: Shared runtime helper (`_common.sh`), preprocessing launcher (`preprocess_pop_fm.sh`), and server sync (`sync_to_server.sh`).
- `tasks/`: Experiment-ID entrypoints (`exp_001.sh`, `exp_002.sh`) supporting `--gpus`, `--dry-run`, and `--daemon`.
- `outputs/<exp_name>/` & `logs/<exp_name>/`: Per-experiment checkpoints, metrics, and flushed logs (lowercased `runtime.exp_name`, ignored by Git).

## Usage on Compute Node (`sichuan-host`)
```bash
# 1. Sync in-project virtual environment (.venv inside repo root)
uv sync

# 2. Preprocess RPE1, Jurkat, and K562_essential onto local NVMe /sketch
bash scripts/preprocess_pop_fm.sh

# 3. Smoke test (--dry-run) or launch decoupled EXP_001 -> EXP_002 in background
bash tasks/exp_001.sh --gpus=6 --dry-run
bash tasks/exp_001.sh --gpus=6 --daemon
bash tasks/exp_002.sh --gpus=6 --daemon
```
