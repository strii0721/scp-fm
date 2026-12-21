# SCP-FM

SCP-FM uses a population encoder and a conditional single-cell decoder (Pop-FM)
and a separate perturbation model over population matrices (SC-FM).
The Pop-FM validation tasks in this checkout cover the first stage only.
The experiment registry is `experiments.md` in the research workspace.
Register each study and its short checks before launching them on a compute node.

## Development

Develop on `dev`, commit with Conventional Commits and push to GitHub.
The compute nodes share one Git checkout and one uv-managed environment.
From the development machine, run `bash scripts/sync_to_server.sh NAME-host`
after pushing. This checks for remote changes, pulls with fast-forward only,
verifies the commit and runs `uv sync --locked`. Run it once per shared checkout.
Avoid updating training code while jobs using that code are running.

The compute-node inventory lives in `resources/cluster_nodes.yaml`. On the
development machine use Python with PyYAML to run `scripts/snapshot_nodes.py`
to refresh it. Pass `--live` for a read-only usage check. A mount of `/`
means that `/sketch` shares the root volume. The installed PyTorch wheel
requires a GPU with compute capability 7.5 or later.

## Node commands

Use the configured login alias and work in `~/Projects/scp-fm`. These examples
use physical GPU indices. Check current usage before choosing cards.

```bash
source scripts/_common.sh
uv sync --locked
uv run --no-sync python -m pytest -q tests/test_pop_*.py
bash tasks/exp_001.sh --list
bash tasks/exp_001.sh --smoke --gpus 0
bash tasks/exp_001.sh --smoke --report
bash tasks/exp_001.sh --gpus 0,1
bash tasks/exp_001.sh --report
uv run --no-sync python scripts/verify_pop_results.py exp_001
uv run --no-sync python scripts/plot_pop_fm_results.py exp_001

bash tasks/exp_002.sh --prepare
bash tasks/exp_002.sh --smoke --gpus 0
bash tasks/exp_002.sh --smoke --report
bash tasks/exp_002.sh --gpus 0,1
bash tasks/exp_002.sh --report
uv run --no-sync python scripts/verify_pop_results.py exp_002
uv run --no-sync python scripts/plot_pop_fm_results.py exp_002
```

A worker claims one independent fit at a time under a file lock. Pass
`--case state`, `--case A`, `--fold 2` (B2), `--method pop` or `--seed 17`
to restrict jobs. Completed runs with matching settings are skipped.
Use `--resume` only to recover matching interrupted runs. Workers save
optimizer checkpoints periodically and retain the best validation weights
after successful scoring. Each worker records the commit ID, device, seed,
effective configuration, parameter counts, training history and metrics.
Short runs use separate directories and validation samples.

## Frozen Pop-FM evaluation

The two experiments in the current Pop-FM proposal use one set of weights.
EXP_001 and EXP_002 remain historical runs. EXP_003 and EXP_004 read the
formal EXP_002 best checkpoints, split manifest and preprocessed expression
cache. Neither task trains a model. Both reject `--prepare` and `--smoke`.

After approval, run the latent comparison first. Check its report before
starting reconstruction. Both tasks support the same `--gpus`, `--cache`,
`--case`, `--fold`, `--method`, `--seed` and `--resume` flags as EXP_002.
An interrupted evaluation restarts only its incomplete jobs. Reports require
the full set of 54 jobs, regardless of the worker filters.

```bash
bash tasks/exp_003.sh --gpus 0,1
bash tasks/exp_003.sh --report
bash tasks/exp_004.sh --gpus 0,1
bash tasks/exp_004.sh --report
```

- EXP_003 draws 100 pairs per condition. A pair contains one sample from each
  held-out pool. Each ordered sample supplies its 16, 32, 64 and 128 cell prefixes.
  All methods and seeds reuse the same indices and per-column permutation streams.
  Only the encoder sees the cells. The reference for each treatment is the
  non-targeting control within the same cell line and split.
- EXP_004 checks the source checkpoint and draw hashes, verifies the IDs against
  the pools and uses the first 20 unmodified pairs of size 128. Only the input
  sample reaches the encoder. The reference sample is used for scoring only.
- Each job records provenance, indices and scores. The reports verify coverage
  and write CSV tables, bootstrap samples, `summary.json` and `sources.json`.
  Copy each result tree with `bash scripts/fetch_results.sh NAME-host exp_003 --verify`
  or the corresponding command for EXP_004. Keep all row indices private.

In EXP_003, `within` is the squared Frobenius distance between two same-condition
codes. `W` averages the treatment and control distances. `D` averages the two
cross-pool treatment-to-control distances. `R` is the mean of `D-W` divided by
the mean of `W`. For 128 cells, `H` is the mean squared length of the two
changes after shuffling genes independently. `T` is their mean inner product
divided by the mean within-condition distance. Empty cells denote inapplicable
or undefined values. `undefined.csv` identifies zero denominators. The primary
interval resamples whole target genes on split B and uses the same eligible
conditions for all three methods.

## Data and results

The shared YAML in `configs/base/` is inherited by task-specific files in
`configs/experiments/`. The raw paths and partition settings are in
`configs/preprocess/pop_fm_shared6836.yaml`. Preprocessing keeps one
row-aligned expression matrix per cell line on local storage and writes
split assignments, barcodes, train-only PCA fits and checksums into
`outputs/exp_002/data/`. The score code checks those files before use.
Keep this directory private. Neither results nor logs are tracked by Git.

If another node needs the same data, run the first command on the source
and the second on the target. These commands use private shared storage
for compressed matrices and verify the uncompressed content. Set
`--cache PATH` on the task if the target uses a different local path.
For temporary storage prefer a private node-local disk directory with enough
free space for 22 GB of matrices. A memory-backed cache under `/dev/shm` may
be removed when the login session ends. Keep that session open from staging
through training or use a persistent cache under `/sketch`.

```bash
uv run --no-sync python scripts/stage_pop_cache.py pack --cache /sketch/chenjiahe26/exp_002
uv run --no-sync python scripts/stage_pop_cache.py unpack --cache /sketch/chenjiahe26/exp_002
```

EXP_001 trains two learned representations for four simulated distributions
and three seeds. The raw expression mean is computed on the same batches.
EXP_002 fits three representations with the same velocity decoder across
one cell split and five target folds, each with three seeds. The test input
is the measured population under the condition being reconstructed.
A separate observed sample is reserved for scoring. The generated values
are in log-normalized expression space.

Results go to `outputs/exp_NNN/{runs,summary}` and `logs/exp_NNN/`.
The summary command enforces complete paired results. On the development
machine run `bash scripts/fetch_results.sh NAME-host exp_001 --verify`
or the same command for `exp_002`. During training, use `--finished-only`
to avoid reading weights still being replaced.

The formal SC-FM pipeline has its own data preparation, model configuration
and gene vocabulary under `configs/` and `resources/`. It requires independently
trained weights on its own feature space.
