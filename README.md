# SCP-FM

SCP-FM uses a population encoder and a conditional single-cell decoder (Pop-FM)
and a separate perturbation model over population matrices (SC-FM).
The Pop-FM validation tasks in this checkout cover the first stage only.

## Experiment records

Register each Pop-FM experiment before launching it on a compute node.
In the research workspace, create one Markdown file per experiment under
`Pop-FM/experiments/`. Use the lowercase experiment name as the filename.
EXP_001 through EXP_004 describe the original model. EXP_005 through EXP_008 use v2. Record the date, objective, datasets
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
missing models and evaluates the checkpoint with the lowest validation objective.
Each task only reads its own output directory and the shared private cache.

| Entry point | Models and jobs | Question |
|---|---|---|
| `tasks/exp_001.sh` | 15 Pop-FM | Can the encoder retrieve an independent sample of the same knockdown? |
| `tasks/exp_002.sh` | 15 Pop-FM | Are both reconstruction distances within a measured reference bound? |
| `tasks/exp_003.sh` | 15 Pop-FM and 15 pseudobulk | Which distribution features improve over gene means? |
| `tasks/exp_004.sh` | 15 Pop-FM and 15 nonlinear mean | How do the two complete encoders compare at similar parameter counts? |

Both sets of four tasks use five held-out target folds B1–B5 and seeds 17, 43, 89.
Each series requires 45 distinct fits. A target has one fold across all
cell lines. Each training perturbation has at least 128 cells. Validation
and test perturbations need 512. Across all five folds, the same 30% of
non-targeting controls enter pretraining and 10% enter validation. The
remaining 60% are unused. All four tests use held-out knockdowns only.
The test pools have independent random streams. All tasks share the first
20 pairs of 128 cells per knockdown. No task trains SC-FM.

### Second series

| Entry point | Models and jobs | Corresponding original evaluation |
|---|---|---|
| `tasks/exp_005.sh` | 15 Pop-FM | EXP_001 |
| `tasks/exp_006.sh` | 15 Pop-FM | EXP_002 |
| `tasks/exp_007.sh` | 15 Pop-FM and 15 pseudobulk | EXP_003 |
| `tasks/exp_008.sh` | 15 Pop-FM and 15 nonlinear mean | EXP_004 |

Each YAML inherits the original evaluation and `configs/base/pop_v2.yaml`.
The two series share the split manifest, held-out draws, scoring functions and
test-time noise streams. A new model key isolates v2 fits. Run a task from a
fresh checkout or reuse the private cache across tasks. A worker performing a
second evaluation of the same training job can wait for the first fit to
finish. Use disjoint filters across nodes when allocating training capacity.

## Node commands

Work in `~/Projects/scp-fm` on a compute node. List jobs without training,
reading data or creating output directories.

```bash
source scripts/_common.sh
uv sync --locked
uv run --no-sync python -m pytest -q
for i in 1 2 3 4 5 6 7 8; do bash tasks/exp_00$i.sh --list; done
```

After registration, choose the experiment and physical GPU indices. The example
below runs only the selected task. Its report requires all jobs in that task.

```bash
exp=exp_006
bash "tasks/$exp.sh" --gpus 0,1
bash "tasks/$exp.sh" --report
uv run --no-sync python scripts/verify_pop_results.py "$exp"
```

Use `--fold 2`, `--method pop`, `--method raw` (EXP_003 or EXP_007),
`--method nonlinear` (EXP_004 or EXP_008), or `--seed 17` to restrict jobs. Use `--resume` to recover an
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

### Original series

Each model trains for 30 to 200 epochs. After warmup, five consecutive epochs
without a relative validation MSE decrease exceeding 0.1% halve the learning
rate. Twenty such epochs trigger early stopping once the minimum is reached.
The lowest validation MSE across all epochs selects the saved weights.

In each run, `history.json` records validation Recall@1 and three SW2 distances every
five epochs and on the stopping epoch. After restoring the selected weights,
the same fixed validation samples and noise are used to compute `best_monitor`
in `fit.json`. These diagnostics use 32 cells per sample and four draws.
Only the validation MSE controls training and checkpoint selection.

### Second series

Use disjoint samples from each training condition, each with the smaller of
128 cells or half the available cells rounded down. Mask the padding for both
input pooling and supervision. All folds fit the per-gene priors, the union
ranking of high-variance genes and within-condition principal directions on
training rows only. The checkpoint includes these tensors. Validation logs report
control distances separately from the knockdown distances.

All three encoders include gene means. Pop-FM also records selected gene
zero rates, raw second moments and statistics of fixed projections under
32 learned centers. Each cell selects four centers after warmup. For retrieval
each field uses a scale estimated from fixed training draws. The decoder
inverts the scale before predicting a probability of expression and a
piecewise linear positive quantile function. A conditional velocity field
models the dependence of within-cell randomized normal scores. The late
distribution loss uses a differentiable four-step sample, with 30 Heun
steps for validation and test sampling.

Validation runs every epoch on four fixed pairs of 128 cells per condition.
The larger of the two line-balanced mean SW2 distances to the input and
independent sample controls scheduling, early stopping and checkpoint
selection. Each history also records component losses, centered distance,
projected mean differences, retrieval, expression errors and, for Pop-FM,
the average weight and effective number of centers on validation draws.

A saved v2 run can be loaded without the training cache. Load the paired
encoder and decoder from one complete run directory.

```python
from src.nn.pop_v2_restore import load_population_v2

model = load_population_v2("outputs/exp_005/runs/B1_pop_17")
# x is a float32 tensor [groups, cells, genes] in the manifest gene order.
p = model.encode(x)
generated = model.decoder.sample(p, num_cells=128)
```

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

For the second series, use the same per-task report and verification
commands with IDs 005–008. After verifying all eight reports locally,
the following optional checks align the two versions and export descriptive
tables to `outputs/exp_00{5,6,7,8}/analysis/`.

```bash
python scripts/verify_pop_series.py --first 5 --compare-original
python scripts/compare_pop_series.py
```

The EXP_005 center_usage.csv file distinguishes the average per-cell
inverse sum of squared weights from the same measure of the pooled
weights, averaged over the three validation lines. Weights belong to one
checkpoint. Center numbers need not correspond between seeds or folds.

The EXP_006 reference_checks.csv file checks every reference draw against
EXP_002 and reports the maximum absolute difference in the two distances.
EXP_008 repeated_scores.csv compares the 4,260 paired knockdown scores
with EXP_007 to distinguish GPU numerical variation from different input
cells or noise. Neither check modifies a score.

The comparison uses the difference of squared full and centered SW2 for
each matching draw. Only then are quantities averaged by condition and
cell line. The version comparisons have no role in checkpoint selection
or formal decisions. For archived runs, verify each original report
at its recorded Git revision. The updated split and scoring fingerprints
prevent reusing old test outputs as new runs. The comparison script
excludes the extra control rows when reading archived results.

The formal SC-FM pipeline has its own data preparation, model configuration
and gene vocabulary under `configs/` and `resources/`. It requires independently
trained weights on its own feature space.
