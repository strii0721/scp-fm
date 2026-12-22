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

Every task can run from an empty workspace. It prepares its data, trains any
missing models and evaluates the checkpoint with the lowest validation loss.
Each task only reads its own output directory and the shared private cache.

| Entry point | Models and jobs | Question |
|---|---|---|
| `tasks/exp_001.sh` | 15 Pop-FM | Can the encoder retrieve an independent sample of the same knockdown? |
| `tasks/exp_002.sh` | 15 Pop-FM | Are both reconstruction distances within a measured reference bound? |
| `tasks/exp_003.sh` | 15 Pop-FM and 15 pseudobulk | Which distribution features improve over gene means? |
| `tasks/exp_004.sh` | 15 Pop-FM and 15 nonlinear mean | How do the two complete encoders compare at similar parameter counts? |
| `tasks/exp_010.sh` | 15 Pop-FM | Does bypassing input LayerNorm on the Value branch improve reconstruction? |

All tasks use five held-out target folds B1–B5 and seeds 17, 43, 89.
EXP_001–004 require 45 distinct fits. EXP_010 trains 15 additional models. A target has one fold across all
cell lines. Each training perturbation has at least 128 cells. Validation
and test perturbations need 512. Across all five folds, the same 30% of
non-targeting controls enter pretraining and 10% enter validation. The
remaining 60% are unused. All tests use held-out knockdowns only.
The original sampling indices are reserved so that excluding controls leaves
the knockdown cells, noise and reference samples unchanged.
The test pools have independent random streams. All tasks share the first
20 pairs of 128 cells per knockdown. No task trains SC-FM.

### EXP_010

Branch `exp/pop-fm/010` starts from `arch/pop-fm/alpha`. The model keeps Key
normalization and feeds the preprocessed expression to the Value MLP. The
encoder and conditional flow decoder are trained jointly from scratch. No
weights are loaded from EXP_002. The task can run from raw data. For a paired
comparison it prefers the shared EXP_002 input cache pinned by the preprocessing
code fingerprint and data ID in the YAML. The current scorer excludes controls.

After `bash tasks/exp_010.sh --prepare --cache "$CACHE"`, check the archived
EXP_002 inputs with `uv run --no-sync python scripts/compare_exp_010.py --check-data-only`.
After reporting and verifying all 15 jobs, run
`uv run --no-sync python scripts/compare_exp_010.py`. The comparison requires
matching saved input manifests, samples, generation noise and reference draws.

## Node commands

Work in `~/Projects/scp-fm` on a compute node. List jobs without training,
reading data or creating output directories.

```bash
source scripts/_common.sh
uv sync --locked
uv run --no-sync python -m pytest -q
for i in 001 002 003 004 010; do bash "tasks/exp_${i}.sh" --list; done
```

After registration, choose the experiment and physical GPU indices. The example
below runs only the selected task. Its report requires all jobs in that task.

```bash
exp=exp_002
bash "tasks/$exp.sh" --gpus 0,1
bash "tasks/$exp.sh" --report
uv run --no-sync python scripts/verify_pop_results.py "$exp"
```

Use `--fold 2`, `--method pop`, `--method raw` (EXP_003),
`--method nonlinear` (EXP_004), or `--seed 17` to restrict jobs. Use `--resume` to recover an
interrupted run with matching settings. Completed jobs are skipped. Workers
lock job directories across the shared checkout. The shell wrapper also
accepts `--daemon`. Pass `--prepare` to prepare inputs alone.

Every Pop-FM daemon writes its own `console.log` and `run.pid` under
`logs/<experiment>/launches/<UTC timestamp>-<host>-<random suffix>/`.
The launch command prints the log path. Per-model logs stay under
`logs/<experiment>/runs/` regardless of which node owns the job.

## Data and weights

The raw sources and split settings are in
`configs/preprocess/pop_fm_shared6836.yaml`. All task configurations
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
model fits. Any task can populate it. The training key includes the dataset
identity, case, method, seed, model and training configuration, population size,
and training code. Each task copies the selected weights, training history and
split metadata into its own output directory. Checksums and validation losses
are checked on reuse. Keep all matrices, cell indices and weights private.

## Training and validation

Each model trains for 30 to 200 epochs. After warmup, five consecutive epochs
without a relative validation MSE decrease exceeding 0.1% halve the learning
rate. Twenty such epochs trigger early stopping once the minimum is reached.
The lowest validation MSE across all epochs selects the saved weights.

In each run, `history.json` records validation Recall@1 and three SW2 distances every
five epochs and on the stopping epoch. After restoring the selected weights,
the same fixed validation samples and noise are used to compute `best_monitor`
in `fit.json`. These diagnostics use 32 cells per sample and four draws.
Only the validation MSE controls training and checkpoint selection.

## Restoring a saved model

Load Pop-FM or either comparison model from a completed run directory.
The loader checks the saved job and weight checksum, then restores the
matching frozen encoder and decoder. Input columns must follow the gene
order in the original manifest.

```python
from src.nn.pop_restore import load_population

model = load_population("outputs/exp_001/runs/B1_pop_17")
```

For an offline audit of archived weights, run
`python scripts/verify_pop_results.py exp_001 --checkpoints-only`. This checks
the saved training configuration, data ID, training history and weight hashes.
When the training code differs, Git must contain the run's recorded revision.
The audit reads historical source files without executing them. It neither
updates the training cache nor verifies the scores. To reproduce full reports
from before the control split change, use the recorded revision in a separate
checkout. Keep the original reports and data manifests together.

## Reports

Use `outputs/<experiment>/summary/summary.json` for decisions and the CSV files
for raw and aggregated values. Reports validate draws against the held-out
pools, check model selection and require a full set of scores.

* EXP_001 computes Recall@1 for nested samples of 16, 32, 64 and 128
  cells over 100 rounds. Test the 128-cell score against chance with 9,999
  candidate label permutations within folds and lines. The confidence
  interval describes the gap. Non-targeting controls are excluded.
* EXP_002 compares generated cells to X and Y. In each replicate, draw C
  from the remaining cells in both pools. Average each distance, then
  take the larger mean. The 950th of 1,000 sorted real maxima defines the
  threshold. See `reference.csv` for all replicates. For each knockdown
  `references.npz` stores C positions within ascending pool indices by
  round, replicate, side and cell, plus both corresponding SW2 distances.
* EXP_003 and EXP_004 use identical X, Y and noise in each paired round.
  For centered SW2, variance MAE, zero-fraction MAE and correlation RMSE,
  `intervals.csv` reports Pop-FM minus baseline. A negative upper 95%
  bound supports a smaller Pop-FM error on that metric. A positive lower
  bound favors the baseline. See `skipped_corr.csv` for rounds with no
  eligible reference gene pairs.
* Interval estimates resample whole target genes 2,000 times, preserving
  equal weighting of the three cell lines.

From the development machine, use `bash scripts/fetch_results.sh NAME-host exp_001 --verify`
for each registered ID. Copy both `outputs/<experiment>/` and `logs/<experiment>/`.
The reusable cache is unnecessary for verifying downloaded reports.
Run `python scripts/verify_pop_results.py exp_001 --job-table` for each task.
The flag checks all per-model logs and builds `logs/<experiment>/job_times.csv`
from verified records, independent of launcher messages. Once all four
are available, `python scripts/verify_pop_series.py` checks the shared data,
weights, samples and generation noise across tasks.

### Comparing saved Pop-FM scores

After checking the four reports, run `python scripts/compare_pop_series.py`.
The script checks that the same cells and noise were used across tasks,
then writes two descriptive tables under each indicated experiment's
`analysis/` directory. Pass `--dest PATH` for a separate output root.

* EXP_002 `sw2_components.csv` separates the squared SW2 distance to an
  independent sample into the squared projected mean difference and the
  squared centered distance. It computes both terms per draw before
  averaging across conditions and cell lines.
* EXP_004 `repeated_scores.csv` quantifies differences when the same Pop-FM
  model is scored in EXP_003 and EXP_004. Archived control rows are excluded.

For another four reports with the same design, `--first N` selects the first
experiment number. Add `--compare-original` to check the split, sample IDs,
noise and reference draws against EXP_001–004 and export the changes in
reported scores. These checks use saved outputs only and do not affect
model selection or formal decisions.

The formal SC-FM pipeline has its own data preparation, model configuration
and gene vocabulary under `configs/` and `resources/`. It requires independently
trained weights on its own feature space.
