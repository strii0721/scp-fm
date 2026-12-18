# SCP-FM: Secant Calibrated Population Flow Matching

Codebase for **Secant Calibrated Population Flow Matching (SCP-FM)** and **Pop-FM** validation experiments.

## Directory Structure
- `configs/`: YAML configurations with `_base_` inheritance (`base/`, `preprocess/`, `experiments/`).
- `src/preprocess/`: Streaming HDF5-to-memmap normalization (`CP10K + log1p`) and gene alignment.
- `src/data/`: Memory-mapped disjoint population-set and single-cell datasets.
- `src/nn/`: `PopulationEncoder`, `ConditionalFlowDecoder`, `PopAutoencoder`, and baselines.
- `src/evaluation/`: Label-free population fidelity metrics and Experiment 1/2 runners.
- `src/cli/`: Modular CLI entrypoints (`preprocess`, `train_pop_ae`, `eval_pop_fm`, `run_exp_001`).
- `tasks/`: Reproducible bash entrypoints with flag overrides (e.g., `--gpus=6`, `--train.lr=1e-4`, `--dry-run`, `--daemon`).
- `outputs/<exp_name>/` & `logs/<exp_name>/`: Per-experiment checkpoints, metrics, and flushed logs (lowercased `runtime.exp_name`, ignored by Git).

## Usage on Compute Node (`sichuan-host`)
```bash
# 1. Sync in-project virtual environment (.venv inside repo root)
uv sync

# 2. Preprocess RPE1, Jurkat, and K562_essential onto local NVMe /sketch
bash tasks/preprocess_pop_fm.sh

# 3. Smoke test (dry-run) or run EXP_001 in background (--daemon survives SSH disconnect; auto-resumes by default)
bash tasks/exp_001_pop_fm_val.sh --gpus=6 --dry-run
bash tasks/exp_001_pop_fm_val.sh --gpus=6 --daemon
```
