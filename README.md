# SCP-FM

SCP-FM uses a population encoder and a conditional single-cell decoder (Pop-FM)
and a separate perturbation model over population matrices (SC-FM).
The Pop-FM validation tasks in this checkout cover the first stage only.

## Experiment records

Register each Pop-FM experiment before launching it on a compute node.
In the research workspace, create one Markdown file per experiment under
`Pop-FM/experiments/`. Use the lowercase experiment name as the filename.
The new series starts with `exp_001.md`. Record the date, objective, datasets
and launch commands in that file. After the run, add the numerical results
as tables without images and write the conclusions in the same file.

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

## Pop-FM experiments

The scripts and commands below implement the previous two-experiment design.
The new series reuses the experiment numbers. Update the tasks to match the
new protocols before running them.

Each task can start in an empty workspace. Choose either task first. Each one
prepares data, trains any missing models, selects the best validation checkpoint,
then evaluates it. Neither entry point reads the other experiment's directory.

| Entry point | Models and jobs | Question |
|---|---|---|
| `tasks/exp_001.sh` | 18 Pop-FM fits | Does the encoding distinguish a perturbation from its matched control? |
| `tasks/exp_002.sh` | 18 Pop-FM and 18 pseudobulk fits | How closely do generated samples reproduce the measured distributions? Which features beyond the mean improve? |

Both use split A, five held-out target folds B1–B5, and seeds 17, 43, 89.
Both use a fixed random stream per split, cell line, condition and held-out pool.
The two pools use separate streams, so the first 20 rounds agree between tasks
even though their total numbers of rounds differ. The evaluation never trains
a perturbation velocity field.

## Node commands

Work in `~/Projects/scp-fm` on a compute node. List jobs without training,
reading data or creating output directories.

```bash
source scripts/_common.sh
uv sync --locked
uv run --no-sync python -m pytest -q
bash tasks/exp_001.sh --list
bash tasks/exp_002.sh --list
```

After approval, choose the experiment and physical GPU indices. The example
below runs only the selected task. Its report requires all jobs in that task.

```bash
exp=exp_002
bash "tasks/$exp.sh" --gpus 0,1
bash "tasks/$exp.sh" --report
uv run --no-sync python scripts/verify_pop_results.py "$exp"
```

Use `--case A`, `--fold 2`, `--method pop`, `--method raw` (pseudobulk in
EXP_002), or `--seed 17` to restrict jobs. Use `--resume` to recover an
interrupted run with matching settings. Completed jobs are skipped. Workers
lock job directories across the shared checkout. The shell wrapper also
accepts `--daemon`. Pass `--prepare` to prepare inputs alone.

## Data and weights

The raw sources and split settings are in
`configs/preprocess/pop_fm_shared6836.yaml`. Both task configurations
inherit `configs/base/pop_validation.yaml`. The first launch builds normalized
expression matrices in `/sketch/chenjiahe26/pop_fm`. Pass `--cache PATH`
to use a private node-local directory with space for about 22 GB of matrices.
If the target node lacks access to the raw sources, stage the cache after
preparation on the source node. The following commands use the same task on
both nodes, with a separate local cache path if needed.

```bash
# Source node
bash tasks/exp_001.sh --prepare
uv run --no-sync python scripts/stage_pop_cache.py pack --experiment exp_001 --cache /sketch/chenjiahe26/pop_fm
# Target node
uv run --no-sync python scripts/stage_pop_cache.py unpack --experiment exp_001 --cache /sketch/chenjiahe26/pop_fm
```

The private cache in `outputs/.pop_fm/` stores reusable split metadata and
model fits. Either task can populate it. The training key includes the dataset
identity, case, method, seed, model and training configuration, population size,
and training code. Each task copies the selected weights, training history and
split metadata into its own output directory. Checksums and validation losses
are checked on reuse. Keep all matrices, cell indices and weights private.

## Training and validation

Each model trains for 30 to 200 epochs. After warmup, five consecutive epochs
without a relative validation MSE decrease exceeding 0.1% halve the learning
rate. Twenty such epochs trigger early stopping once the minimum is reached.
The lowest validation MSE across all epochs selects the saved weights.

In each run, `history.json` records validation R and three SW2 distances every
five epochs and on the stopping epoch. After restoring the selected weights,
the same fixed validation samples and noise are used to compute `best_monitor`
in `fit.json`. These diagnostics use 32 cells per sample and four draws.
Only the validation MSE controls training and checkpoint selection.

## Reports

Use `outputs/<experiment>/summary/summary.json` for decisions and the CSV files
for raw and aggregated values. Reports validate draws against the held-out
pools, check model selection and require a full set of scores.

* EXP_001 computes R at 16, 32, 64 and 128 cells over 100 rounds. Only the
  128-cell result on B determines the decision. The lower bound of the 95%
  interval must exceed zero. Undefined denominators appear in `undefined.csv`.
* EXP_002 uses 20 rounds of 128 cells. Both Pop-FM SW2 distances to the input
  and independent sample must be at most the observed split-half distance.
  For centered SW2, variance MAE, zero-fraction MAE and correlation RMSE,
  `intervals.csv` reports paired Pop-FM minus pseudobulk differences.
  A negative upper 95% bound supports a smaller error. See `skipped_corr.csv`
  for rounds with no eligible reference gene pairs.
* Interval estimates resample whole target genes 2,000 times, preserving
  equal weighting of the three cell lines. Control reconstructions are
  reported separately.

From the development machine, use `bash scripts/fetch_results.sh NAME-host exp_001 --verify`
or select `exp_002`. Copy both `outputs/<experiment>/` and `logs/<experiment>/`.
The reusable cache is unnecessary for verifying downloaded reports.

The formal SC-FM pipeline has its own data preparation, model configuration
and gene vocabulary under `configs/` and `resources/`. It requires independently
trained weights on its own feature space.
