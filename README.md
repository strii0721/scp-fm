# SCP-FM: Secant Calibrated Population Flow Matching

Codebase for **Secant Calibrated Population Flow Matching (SCP-FM)**, comprising:
1. **Stage 1 (`Pop-FM`)**: Unpaired population kernel-moment encoder and endpoint-guided full-rank conditional flow matching decoder mapping cell populations into compact fixed-shape latent matrices $P \in \mathbb{R}^{(S+1) \times d}$ without pseudo-pairing or pseudobulk distortion.
2. **Stage 2 (`SC-FM`)**: Self-consistent secant flow matching over `(P_0, P_1)` conditioned on perturbation triples $p = (i, d, c)$ with EMA self-distillation and latent population $\mathrm{MMD}^2$ + covariance calibration, aligned to the canonical HGNC protein-coding gene space (`resources/cellgemma_hgnc_vocab.json`).

## Directory Structure
- `configs/`: YAML configurations with `_base_` inheritance (`base/`, `preprocess/`, `experiments/`), including `sc_fm_model.yaml`, `scp_fm_cellgemma.yaml`, and `scp_fm_stage2_template.yaml`.
- `resources/`: Canonical HGNC protein-coding gene vocabulary (`cellgemma_hgnc_vocab.json`).
- `src/preprocess/`:
  - Stage 1 streaming HDF5-to-memmap alignment (`CP10K + log1p` on 6,836 common genes).
  - Stage 2 `GeneVocabulary` (`gene_vocab.py`) and 5-dataset streaming preprocessors (`scp_fm_preprocess.py`: `VCC_25/H1`, `Kolf_26`, `Norman_19`, `Frangieh_21`, `XAtlas_25`).
- `src/data/`: Memory-mapped disjoint population datasets (`PopDataset` & `FormalDatasetHandle`, `ConditionGroupedPopulationSampler`).
- `src/nn/`:
  - Stage 1: `PopulationEncoder`, `ConditionalFlowDecoder`, `PopAutoencoder`, and `SingleCellAutoencoder`.
  - Stage 2: `PerturbationConditionEncoder` `(i, d, c)`, `SecantVelocityNet` (`AdaLN-Zero` + `EMAVelocityModel`), `LatentPopulationCalibrationLoss`, and two-stage `SCPFMModel`.
- `src/evaluation/`: Label-free `Pop-FM` metrics (`pop_fm_eval.py`) and cross-perturbation evaluation metrics (`perturbation_metrics.py`).
- `src/cli/`: Modular CLI entrypoints (`preprocess`, `train_pop_ae`, `eval_pop_fm`, `preprocess_scp_fm`, `train_sc_fm`, `eval_scp_fm`).
- `scripts/`: Shared runtime helper (`_common.sh`), HGNC builder (`build_hgnc_vocab.py`), validation figure generator (`plot_pop_fm_results.py`), preprocessing launchers (`preprocess_pop_fm.sh`, `preprocess_scp_fm.sh`), and server sync (`sync_to_server.sh`).
- `tasks/`: Registered experiment-ID entrypoints (`exp_001.sh`–`exp_004.sh`) supporting `--gpus`, `--dry-run`, and `--daemon`.
- `tests/`: Automated unit & smoke tests (`test_pop_fm_smoke.py`, `test_scp_fm_smoke.py`).
- `outputs/<exp_name>/` & `logs/<exp_name>/`: Per-experiment checkpoints, metrics, and flushed logs (lowercased `runtime.exp_name`, ignored by Git).

## Quick Usage (`sichuan-host`)
```bash
# 1. Sync in-project virtual environment (.venv inside repo root)
uv sync

# 2. Build canonical ~19k HGNC protein-coding gene vocabulary
uv run --no-sync python scripts/build_hgnc_vocab.py

# 3. Run automated Stage-1 & Stage-2 verification suite
bash -c 'source scripts/_common.sh && uv run --no-sync pytest -v'

# 4. Registered Pop-FM validation runs (always register new EXP_XXX in experiments.md first)
bash tasks/exp_003.sh --gpus=2 --daemon
bash tasks/exp_004.sh --gpus=2 --daemon
```
