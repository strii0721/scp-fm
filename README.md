# SCP-FM

SCP-FM uses a population encoder and a conditional single-cell decoder (Pop-FM)
and a separate perturbation model over population matrices (SC-FM).

## Experiment numbers

All three experiment directories share one chronological sequence. Keep the
Markdown record in the directory of the module being tested. Check all three
directories before allocating a number, including registered studies that
have no saved outputs. A revision of an existing experiment keeps its number.

| Record directory | Branch | Study |
| --- | --- | --- |
| `experiments/` | `exp/scp-fm/079` | End-to-end Norman perturbation prediction |
| `SC-FM/experiments/` | `exp/sc-fm/080` | Mean expression before and after decoding |
| `SC-FM/experiments/` | `exp/sc-fm/081` | Mean-space prediction |
| `Pop-FM/experiments/` | `exp/pop-fm/082` | Population encoder retrieval and distance preservation |

Use the corresponding experiment branch for its full implementation. The
entry point and configuration for these studies are `tasks/exp_NNN.sh` and
`configs/experiments/exp_NNN.yaml`. Logs and artifacts go directly in
`logs/exp_NNN/` and `outputs/exp_NNN/`. For migrated runs, keep the original
training configuration in the run's `provenance/` directory when its paths or
number have changed. The recorded model and score identities depend on it.

## Pop-FM EXP_082

This branch evaluates the encoder shared by alpha and gamma without a decoder.
All five learned representations use the same synthetic retrieval tasks and
three seeds. Selection uses validation retrieval loss only. The reference
based on gene means has no trained weights.

The run requires the frozen EXP_002 split and expression cache specified by
`configs/experiments/exp_082.yaml` and its base files. On a training node run

```bash
uv sync --frozen
tasks/exp_082.sh --gpus 0,1,2
```

Use `--stage prepare` on each node to check the local cache. The `train` and
`reference` stages can run concurrently. The latter computes the exact
all-gene Wasserstein distances once and accepts `--cpu-workers N`. The
`score` stage loads each selected encoder, then `summary` compares the
distances on the same held-out samples. To restrict `train` or `score` to
specific runs, pass e.g. `--jobs full:17,product:17`.

Outputs and logs default to `outputs/exp_082/` and `logs/exp_082/` in the main
checkout, including when launched inside a Git worktree. Override the checkout
root with `--project PATH`. The `summary/` subdirectory contains

- `results.csv` with the eight retrieval and ordering rates and the validation-scaled Stress.
- `comparisons.csv` with the 40 registered one-sided comparisons, including paired contrasts.
- `seeds.csv`, `cell_lines.csv`, `conditions.csv` and `*_scores.npz` with progressively more detailed results.
- `results.json` with the aggregate results, diagnostics and counts of ties.

To recount the results from the saved distances, run
`uv run --frozen --no-sync python scripts/verify_pop_fm_082.py /path/to/outputs/exp_082`.
The audit verifies the selected epochs, paired draws, scores and confidence
bounds. Add `--scores-only` if the fitted weights were subsequently removed.
Use `--variance-order` separately to inspect the recorded ordering comparisons
by query variance. This descriptive check was added after inspecting the scores
and has no role in the registered decisions.

## Source layout

The `dev` branch contains all five Pop-FM architectures. Import the
architecture used by the checkpoint or experiment. Each keeps its original
model inputs, training objective and checkpoint format.

| Package | Entry points | Purpose |
| --- | --- | --- |
| `src.nn.pop_fm.alpha` | `PopAutoencoder`, `load_population` | Population encoder and conditional flow decoder |
| `src.nn.pop_fm.beta` | `PopulationV2`, `load_population_v2` | Moment encoder and conditional rank decoder |
| `src.nn.pop_fm.gamma` | `FrozenPopulationMLP`, `NormanPopulationMLP` | MLP decoder with a frozen or jointly trained encoder |
| `src.nn.pop_fm.delta` | `PopFMDelta` | Grouped population distributions |
| `src.nn.pop_fm.epsilon` | `PopFMBlocks`, `PopFMEpsilon` | Expression dictionaries and the earlier projection model |

For example, load the classes for multiple architectures in the same process.

```python
from src.nn.pop_fm import alpha, beta, gamma, delta, epsilon
from src.nn.sc_fm.epsilon_flow import EpsilonVelocity
from src.nn.scp_fm import SCPFMModel
```

- `src/nn/pop_fm/shared/` holds reusable sampling, projection and interval routines.
  `src/nn/sc_fm/` contains the velocity models and loss functions.
  `src/nn/scp_fm/` combines the two stages.
- `src/preprocess/`, `src/data/`, `src/evaluation/` and `src/cli/` group code by
  task. Benchmark adapters live in the corresponding `benchmarks/` packages.
  `src/review/epsilon/` runs archived evaluations against their pinned code.
- Keep using the existing `tasks/*.sh` and `scripts/*.sh` entry points.
  For direct Python imports or `python -m`, use the nested package names.
  Config loaders accept the old component paths in saved YAML files.

Beta uses `configs/base/pop_v2.yaml`, the training features in
`src.data.pop_fm.pop_v2` and `PopulationV2.paired_losses`. The original
EXP_005–008 runners remain on `arch/pop-fm/beta`. The EXP_001–004 runner
on `dev` is specific to alpha.

For the SCP-FM CellFlow experiment, `dev` contains preparation and training.
The experiment-specific prediction and scoring code is on `exp/scp-fm/079`.

## Reusable epsilon checkpoint

A single checkpoint contains the ordered gene names, training projection and
learned expression dictionary. Load it on CPU or with `device="cuda:0"`.
Use a dense, finite, nonnegative float32 array `x` in the training expression
space. Preserve its gene order. Each row represents a cell in the same group.

```python
from src.nn.pop_fm.epsilon import PopFMBlocks

model = PopFMBlocks.load("outputs/exp_058/models/Replogle_22_RPE1.npz")
code = model.encode(x, genes=gene_ids)
sample = model.decode(code, cells=128, seed=17)
```

The code carries the original population size. The decoder checks the
optional `support_size` if supplied. For double-precision cross moments
call `model.encode(x, genes=gene_ids, cross_bits=64)`. This reduced incorrect
expression indices in the Norman audit, at higher memory cost. The default
remains 32 bits for the cross moment and 64 bits for both symmetric moments.
Use `code.moments.bytes_used()` to check actual tensor storage.

For a new cell line, pass only its training matrix and one training condition
label per row. Configure the maximum input count before fitting. The number of
positive within-condition principal components must cover this capacity.
A larger capacity increases the moment storage, including for small populations.
`model.code_bytes` gives the tensor payload for one population.

```python
from src.utils.config import load_config

cfg = load_config("configs/base/pop_fm_epsilon.yaml")
new = PopFMBlocks.fit(train_x, genes=gene_ids, conditions=train_conditions, config=cfg)
new.save("outputs/my_project/population.npz")
```

To export an existing archive run
`python -m src.cli.pop_fm.epsilon.export_blocks --line Replogle_22_RPE1 --dest outputs/exp_058/models/Replogle_22_RPE1.npz`.
For a full-condition archive use `--condition outputs/exp_056` in place of
`--line Replogle_22_RPE1`. The command checks that every parameter survives
serialization and refuses to overwrite an existing file.

## Independent sampling with the epsilon model

Use the fitted two-gene dictionaries with the original 128-cell populations.
The inputs must be in the same log-normalized space and order as the selected
cell line. This example draws a new batch from the reconstructed population.

```python
from src.nn.pop_fm.epsilon import PopFMBlocks

model = PopFMBlocks.from_outputs("outputs", "Replogle_22_RPE1", dictionary="exp_058")
code = model.encode(x, genes=gene_ids)
support = model.reconstruct(code, support_size=len(x))
sample = model.decode(code, support_size=len(x), cells=128, seed=17)
```

Choose `Nadig_24_Jurkat`, `Replogle_22_K562_essential`, or `Replogle_22_RPE1`.
The loader requires the corresponding training projection in
`outputs/exp_048/shared/<line>` and dictionary files in `outputs/exp_058/<line>`.
Use `dictionary="exp_052"` to reproduce the 12-level model. Omitting the argument
still selects that earlier model. EXP_058 uses 16 levels at the same code size.
It checks their digests. The per-population code has no table of original cells.
It contains two packed double-precision moments and one single-precision matrix.
Keep both dtypes intact. The model distinguishes a fixed reconstruction and
independent sampling with replacement from it. Repeated rows are expected.

The discrete leaf assignments were validated for reconstruction of observed
populations. Predicted moments may change those assignments. The decoder is
not designed for backpropagation through the lookup operation.

Load a fit sized for complete Adamson or HepG2 conditions using
`PopFMBlocks.from_condition("outputs/exp_056")` or
`PopFMBlocks.from_condition("outputs/exp_057")`. Set the output count with `cells`.
Each model has its own training population, ordered genes and maximum input
size in `model.capacity`. Enlarging the requested output does not recover
missing input information. With more input rows than the key dimension,
individual profiles cannot generally be separated. The public loader rejects
inputs larger than the fitted capacity.

## Earlier epsilon interval decoder

The spectral encoder averages projection products and per-gene interval features.
Its decoder estimates cell projections from the moments, ranks values inside each
gene, then applies one projection correction. It never takes input rows or
cell identifiers from outside the population code.

```python
from src.nn.pop_fm.epsilon import PopFMEpsilon

model = PopFMEpsilon.from_outputs("outputs", "Replogle_22_RPE1", device="cpu")
code = model.encode(x, genes=gene_ids)
y = model.decode(code, cells=len(x), seed=17)
```

For the fitted 6,836-gene models use the exact ordered gene list and CP10K log1p
preprocessing from the corresponding line. The other two line names are
`Nadig_24_Jurkat` and `Replogle_22_K562_essential`. The loader reads
`outputs/exp_046/shared/<line>/{basis.npz,mixture.json}` and
`outputs/exp_048/shared/<line>/{projection.npz,projection.json}`.
These files contain the shared training parameters used by EXP_049.
The compact symmetric arrays require float64. The remaining arrays use float32.
Each code uses 2,050,552 bytes of tensor data plus a model identifier.

The reconstruction comparison used 128 input and 128 output cells. The decoder
returns one jointly sampled population. Cells in that batch are dependent.
With more than 129 distinct input rows the projection key matrix cannot have
full row rank. Near-duplicate keys may be numerically unstable. The reported
scores apply to encoded measurements. They give no guarantee for endpoints
predicted by a separate flow model.

## Pop-FM delta

The four-group reconstruction model takes a complete population in the original
preprocessed expression space. Its representation has four rows. Each row holds
the expression-interval features for all genes and the upper triangle of a
projected second-moment matrix with an intercept. The fitted dictionary,
projection and group boundaries come only from training cells.

Use the checked-out architecture code and the saved outputs. The example takes
an input matrix `x` and its ordered gene identifiers `gene_ids`.

```python
from src.nn.pop_fm.delta import PopFMDelta

model = PopFMDelta("outputs/exp_044", device="cpu")
code = model.encode(x, genes=gene_ids)
y = model.decode(code, cells=len(x), sampling="stratified", seed=17)
```

The input must have the same gene names, order and transformation as the
fitted data. The model exposes the expected order through `model.genes`.
The output is nonnegative expression on that same scale. The output count
may differ from the input count. Each call uses the entire input.

- Choose `independent` for independent draws conditional on the population code.
- Choose `stratified` for one representative batch. Group allocations and ranks
  are coupled across generated cells. A count-matched batch can have nearly
  identical gene detection rates by construction.

| Fitted population | Model directory | Dictionary |
| --- | --- | --- |
| Norman | `outputs/exp_042` | Pass `basis_path="outputs/exp_035/shared/basis.npz"` |
| Adamson | `outputs/exp_044` | Located in `shared` |
| Replogle HepG2 | `outputs/exp_045` | Located in `shared` |
| RPE1, Jurkat or K562 | `outputs/exp_046/shared/<line>` | Located beside `mixture.json` |

To move a model, copy its matching `mixture.json` and `basis.npz` into one
directory. The loader checks the recorded SHA-256 digest before use.
Genetic perturbation prediction with SC-FM and decoding of predicted latent
endpoints have separate validation requirements.

## Experiment records

Register each Pop-FM experiment in the research workspace before launching it.
Use one Markdown file under `Pop-FM/experiments/` per experiment. Add the group
to `Pop-FM/experiments.md` and update the experiment roadmap. Keep a single
table of final scores in the individual file and describe what the data support.

## Development

Make shared changes on the active architecture branch. Start each experiment
from its latest commit on a branch named `exp/pop-fm/NNN`. Merge supported changes
back using `git merge --no-ff`. Use Conventional Commits and push to GitHub.
Use a separate Git worktree for each running branch on the shared home volume.
Pull its pinned code before running a task with the uv environment. Keep samples
under `/sketch/chenjiahe26` and retrieve results and logs with rsync.

The compute-node inventory lives in `resources/cluster_nodes.yaml`. On the
development machine use Python with PyYAML to run `scripts/snapshot_nodes.py`
to refresh it. Pass `--live` for a read-only usage check. A mount of `/`
means that `/sketch` shares the root volume. The installed PyTorch wheel
requires a GPU with compute capability 7.5 or later.

## EXP_019 inference with the earlier MLP

EXP_019 trains on up to 128 measured cells per condition. To use an existing
multi-kernel checkpoint, pass all measured cells for a test condition to the
encoder and request the number of cells the decoder should generate in one call.

```bash
bash tasks/exp_019.sh --loss mk_mmd --full-input --stage infer \
  --split 0 --seed 17 --gpus 0 --condition 'AHR+FEV' --output-cells 512
```

Omit `--condition` to reconstruct every test condition separately. The default
output count is 128. Use `--output-cells observed` to match each condition's
measured count. Use `--round` to change the noise draw (default 0). Selecting
one condition uses the same noise as selecting it within the whole split.

The command uses the prepared Norman cache, the original sampling plan and
the paired checkpoint, falling back to the original multi-kernel checkpoint
when the paired weights are absent. It never trains or scores a model.
It prints the path of `reconstructed.npz` under
`outputs/exp_019/full_input/mk_mmd/inference/`. For condition `labels[i]`,
read `expression[offsets[i]:offsets[i+1]]` in the original model gene order.
The registered paired evaluation (`--full-input --stage run`) still compares
the original draw and the full input with 128 generated cells for each.

## Shared Pop-FM dataset

Run `bash scripts/preprocess_pop_fm.sh` on a compute node after `uv sync --locked`.
The defaults live in `configs/preprocess/pop_fm_dataset.yaml`. Each node stores
the dataset under `/sketch/chenjiahe26/pop-fm-dataset-exp-002/` and the expression
matrices under `/sketch/chenjiahe26/pop_fm_354ecd0/`. Keep both outside the
project and sync only experiment results and logs back to the project.

The scratch disks are local to each node. When adding a node, copy the entire
dataset directory from a verified node to the same path, including `sampling/`.
Use `bash scripts/preprocess_pop_fm.sh --verify` to check the split, test
draws and dataset ID. Run the command without `--verify` to also check
the matrix cache. Use `--cache PATH` for a different matrix cache and
`--output PATH` for a different dataset directory. This command performs
no model training.

One fixed split is shared by all models and seeds. A knockdown with at least
512 cells in a given line contributes all its cells to the test set. Exclude
every test target across all cell lines from training, even in lines where
it has fewer than 512 cells. Other conditions enter the training set with
at least 128 cells. Shuffle the sorted training targets with Python seed
6427 and reserve the first 10% for internal validation. The original 30%
fitting and 10% validation control cells retain their IDs. No controls enter
the test set. Only fitting cells enter PCA, variance ranking and MMD calibration.

Each dataset directory contains the following files.

* `data/manifest.json` records settings, fit statistics and checksums.
* `data/targets.json` lists training targets by internal role and the test targets.
* `data/summary.csv` and `data/conditions.csv` report counts and exclusions.
  Cell totals include controls. The condition counts exclude them.
* `data/<line>/rows.npz` contains raw-order labels, batches, barcodes and two
  Boolean masks `train` and `test`. Rows with neither flag are excluded.
* `data/<line>/train.npz` holds the original row indices for fitting and internal
  validation. Their disjoint union is exactly the training set.
* `data/<line>/statistics.npz` contains the PCA, projections and feature ranking.
  The manifest records the three MMD bandwidths for the line.
* `sampling/<line>.npz` stores sorted condition names and `pairs` with axes
  condition, X/Y, round, cell. For each of 100 rounds, permute all test rows
  in the condition and keep two disjoint consecutive groups of 128. Reuse
  the first 20 X draws for reconstruction across models and training seeds.

Use `PopulationData.load(root, entry)` in `src.data.pop_fm.pop_partitions` for each
entry in `manifest["datasets"]` to load row IDs and test draws. Historical experiment entry points below retain
their own validation split, checkpoints and evaluation protocol. Do not use
the shared test samples for model selection or early stopping.

### Fixed reconstruction draws and references

Use `configs/preprocess/pop_fm_shared.yaml` after preparing the shared split.
Run the first command on each node or copy the published files. Run the
second once and copy its entire `shared/references/` directory to the other
nodes. Verify the checksums and recompute the aggregate on each node.

```bash
bash scripts/prepare_pop_fm_shared.sh draws
CUDA_VISIBLE_DEVICES=0 bash scripts/prepare_pop_fm_shared.sh references
bash scripts/prepare_pop_fm_shared.sh verify
```

The output is inside the dataset directory. The draw manifest records the
input dataset ID, sorted conditions, seed order, random streams and checksums.
Use `SharedDraws.load(root / "shared" / "draws", manifest, line)` with the
**draw** manifest. Its `batch(condition, round_index, seed)` returns raw
row IDs, positions and standard normal noise. Rounds are zero based.

* `shared/draws/<line>/input_ids.npy` fixes the first 20 X samples.
  `positions.npy` stores 1,000 ordered draws per input and training seed.
  Use `matrix[ids[positions[b]]]` to recover the b-th resample, including
  duplicate cells. `noise.npy` stores one float32 matrix per input and seed
  for EXP_002, EXP_009 and EXP_012 only.
* `shared/references/<line>/scores.npy` holds errors against X, in condition,
  round, training seed, replicate and metric order. `valid_genes.npy` flags
  which training-selected genes vary in each X. All unordered pairs among
  those genes enter the correlation error.
* `shared/references/replicates.csv` averages rounds, then seeds, conditions
  within each line, and finally lines with equal weight. `tau.csv` stores
  the 950th smallest value in each column. All six registered reconstruction
  experiments use the same reference file.

## Historical Pop-FM experiments

Every task can run from an empty workspace. It prepares its data, trains any
missing models and evaluates the checkpoint with the lowest validation loss.
Each task only reads its own output directory and the shared private cache.

| Entry point | Models and jobs | Question |
|---|---|---|
| `tasks/exp_001.sh` | 15 Pop-FM | Can the encoder retrieve an independent sample of the same knockdown? |
| `tasks/exp_002.sh` | 15 Pop-FM | Which of the nine reconstruction scores are within their empirical bounds? |
| `tasks/exp_003.sh` | 15 Pop-FM and 15 pseudobulk | Which distribution features improve over gene means? |
| `tasks/exp_004.sh` | 15 Pop-FM and 15 nonlinear mean | How do the two complete encoders compare at similar parameter counts? |

The four tasks use five held-out target folds B1–B5 and seeds 17, 43, 89.
The full series requires 45 distinct fits. A target has one fold across all
cell lines. Each training perturbation has at least 128 cells. Validation
and test perturbations need 512. Across all five folds, the same 30% of
non-targeting controls enter pretraining and 10% enter validation. The
remaining 60% are unused. All four tests use held-out knockdowns only.
The original sampling indices are reserved so that excluding controls leaves
the knockdown cells, noise and reference samples unchanged.
The test pools have independent random streams. All tasks share the first
20 pairs of 128 cells per knockdown. No task trains SC-FM.

## Node commands

Work in `~/Projects/scp-fm` on a compute node. List jobs without training,
reading data or creating output directories.

```bash
source scripts/_common.sh
uv sync --locked
uv run --no-sync python -m pytest -q
for i in 1 2 3 4; do bash tasks/exp_00$i.sh --list; done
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
from src.nn.pop_fm.alpha import load_population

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

## Pop-FM evaluators

The public classes in `src.evaluation` follow the two groups of metrics in
section 4 of the Pop-FM proposal. Both expose `evaluate(model, data, seed,
dest, device)` for a frozen run and `report(root, dest, manifest)` for a
study. Use the CLI to verify run fingerprints and sample identities before
reporting a study.

* `LatentEvaluator.score(queries, candidates)` returns per-query Recall@1
  credit for aligned encodings shaped `[round, condition, ...]`. Ties share
  one point. The study report uses a shared permutation within each fold
  and cell line.
* `ReconstructionEvaluator.score(generated, y=y, stats=stats)` returns per-round
  errors. `evaluate_condition` below also draws real references and returns
  all nine decisions for one condition and training seed. Both take expression
  values in the same gene order and normalization used for training.

```python
from src.evaluation import ReconstructionEvaluator
from src.utils.config import load_config

cfg = load_config("configs/experiments/exp_002.yaml")
evaluator = ReconstructionEvaluator(cfg)
metrics = evaluator.evaluate_condition(
    generated, expression, pools, ids, stats,
    stream=[cfg["evaluation"]["seed"], seed, case_index, condition_index, 83],
)
for name, row in metrics.items():
    print(name, row["t_model"], row["tau"], row["supported"])
```

By default the evaluator returns all nine scores. Pass a list such as
`metrics=["mean_l2"]` to `score`, `references`, `evaluate_condition`, `evaluate`
or `report` to select metrics. For a complete run, set `evaluation.metrics` in
YAML so scoring, verification and reporting share the same list. Use a fresh
output directory for a partial report. The mean-only path needs no PCA,
selected genes or assignment solver. The paired comparisons retain their
four prespecified errors.

Here `expression` is the cell-by-gene matrix. `pools` holds the two disjoint
arrays of eligible row indices. `ids` contains the X and Y row indices with
shape `[2, rounds, cells]`, and `generated` has shape `[rounds, cells, genes]`.
Use the fold and cell line's training statistics (`mean`, `components`,
`directions` and `selected`). The case and condition indices come from the
saved sampling plan. Use a common seed stream for paired models.

| Score | Space | Compared to |
|---|---|---|
| `w2` | All genes, exact minimum-cost assignment | Y |
| `centered_w2` | All genes, centered by each sample's gene means | Y |
| `mmd2` | Unbiased squared MMD with a fixed mixture of Gaussian kernels on all genes | Y |
| `sw2` | 256 projections of 50 training PCs | Y |
| `centered_sw2` | Centered projected distributions | Y |
| `mean_l2` | Euclidean distance between sample means across all genes | Y |
| `variance_mae` | Sample variances (denominator n − 1) on all shared genes | Y |
| `zero_mae` | Exact zero fractions on all shared genes | Y |
| `corr_rmse` | Pearson correlations on pairs of the 200 training-selected genes that vary in Y | Y |

For `mmd2`, shuffle sorted training cell IDs within each fold and line using
`[evaluation.seed, fold_index, line_index]` with zero-based indices. Pair
consecutive cells, ignoring the last if needed. Multiply the median Euclidean
pair distance by `evaluation.mmd_scales` to obtain the Gaussian bandwidths.
The evaluator saves `mmd_bandwidths.json` and uses the same values for all
model seeds and real references. For direct calls pass the fitted values in
`stats["mmd_bandwidths"]`. Average the kernels, exclude the two within-sample
diagonals, retain every cross-sample term and preserve negative estimates.

Compute `mean_l2` before averaging rounds. Use all shared genes without
normalizing by the gene count. Compute `centered_w2` separately for every generated sample and every draw of C.
Subtract the squared distance between the two gene means from the corresponding
squared W2, take the square root, then aggregate. Centering uses all genes.

X conditions generation. Only the independent sample Y is used for scoring.
For each round, exclude the cells in X and Y and sample C without replacement,
taking half of its cells from each pool. Use the same C for all nine metrics.
Average each `generated_holdout_<metric>` over rounds, seeds, conditions and
cell lines in order. For each reference replicate, aggregate the errors between
C and Y in the same order. The default bound `tau` is the 950th of 1,000 sorted
replicate means. Each metric passes when `t_model <= tau`.

Only Y determines which gene pairs have nonzero variance. A round with no
eligible pairs is excluded from the model and reference correlation means.
If any cell line loses all pairs, correlation has a null bound and decision.

## Reports

Use `outputs/<experiment>/summary/summary.json` for decisions and the CSV files
for raw and aggregated values. Reports validate draws against the held-out
pools, check model selection and require a full set of scores.

* EXP_001 computes Recall@1 for nested samples of 16, 32, 64 and 128
  cells over 100 rounds. Test the 128-cell score against chance with 9,999
  candidate label permutations within folds and lines. The confidence
  interval describes the gap. Non-targeting controls are excluded.
* Reconstruction runs write all nine decisions to `metrics.csv` and
  `summary.json` under `metrics`. `metric_references.csv` contains the
  replicate scores used for the nine bounds. Each run's `references.npz`
  stores positions for C and nine arrays per condition with dimensions
  [round, replicate, 1]. The single column is the error against Y.
  When `sw2` is selected, `overall.csv`, `reference.csv` and the top-level `sw2`
  entry report the sliced distance against Y. For archived paired runs,
  extract the Y scores and reference columns before aggregating. The former
  maximum and its bound cannot be used as the new score or bound.
* EXP_003 and EXP_004 use identical X, Y and noise in each paired round.
  Both paired comparisons retain the original 200-gene set for variance,
  zero fractions and correlation. For centered SW2 and these three errors,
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

### Replay a historical evaluation with epsilon

Use the corresponding experiment branch and retain the historical Git objects and benchmark caches. The pinned scorer runs in a temporary checkout. It reads registered splits from the original output tree, checks their saved digests, and uses the original test and gene order. It neither reads nor trains any gamma model. If the protocol requires a validation index or test PCA file removed after scoring, it is rebuilt outside the historical tree and checked against its original checksum.

For example, from the EXP_069 branch with the shared outputs and data directories linked into the workspace, run:

```bash
bash tasks/exp_069.sh --gpus 0
```

The phases are `--stage prepare`, `--stage fit`, `--stage score`, and `--stage summary`. Workers may partition `--split`, and scores may be computed by `--seed` and `--round`. Run summary once when all parts are ready. For PRiMeFlow, use `--stage projection` after preparation on the original scoring hardware to verify the exact test PCA file before scoring. The scorer also performs this check automatically. Use `--scratch` for temporary decoded leaf indices and `--original-outputs` for the original scoring artifacts. Discard temporary indices after verifying the summary. Evaluation retains per-round scores and checksums, not all virtual cells.

Each split uses the largest test population size capped at the positive training projection rank. The full input passes the unchanged moment encoder even if a population exceeds that rank. In that case exact recovery is not guaranteed. See coverage.csv for the actual component counts. Only the measured test cells enter the encoder. Each dictionary is fitted with one training profile per training group. Reusing the symmetric eigendecomposition across dictionaries does not mix the dictionary-specific cross matrices. The decoded leaf indices are drawn with replacement before looking up their trained centers, which is equivalent to sampling the corresponding reconstructed profiles.
