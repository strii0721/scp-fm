"""PerturbDiff Table 4. Score all HepG2 perturbations together in log1p space."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

METRICS = (
    "r2",
    "overlap_at_N",
    "precision_at_N",
    "de_spearman_sig",
    "de_direction_match",
    "de_spearman_lfc_sig",
    "pr_auc",
    "roc_auc",
    "pearson_delta",
    "mse",
    "mae",
    "discrimination_score_l1",
    "discrimination_score_l2",
    "discrimination_score_cosine",
)
_CONTROL = "non-targeting"
_LFC = "de_spearman_lfc_sig"
_ES = "de_spearman_sig"


def _weighted_r2(pred, real):
    """Weight each condition by its observed size, excluding controls."""
    from sklearn.metrics import r2_score

    weights = [len(real[k]) for k in real]

    def mean(groups):
        means = [groups[k].mean(axis=0, dtype=np.float64) for k in real]
        return np.average(means, weights=weights, axis=0)

    return float(r2_score(mean(real), mean(pred)))


def _u_and_ties(target, ref, ref_ties):
    """Mann–Whitney U and tie correction, with sorted controls shared by all targets."""
    u = np.zeros(len(ref))
    ties = ref_ties.copy()
    for gene in range(len(ref)):
        values = np.sort(target[gene])
        pos = 0
        while pos < len(values):
            v = values[pos]
            end = pos + 1
            while end < len(values) and values[end] == v:
                end += 1
            left = np.searchsorted(ref[gene], v)
            right = np.searchsorted(ref[gene], v, side="right")
            t, s = end - pos, right - left
            u[gene] += t * (left + right) / 2
            # The control contribution s^3 - s was counted once. Replace
            # it by (s + t)^3 - (s + t) for the combined tied observations.
            ties[gene] += t * (t * t - 1 + 3 * s * (s + t))
            pos = end
    return u, ties


@lru_cache(maxsize=1)
def _compiled_ranks():
    # Keep training and unrelated benchmarks independent of the evaluation stack.
    from numba import njit

    return njit(nogil=True, cache=True)(_u_and_ties)


def _reference(control):
    ref = np.ascontiguousarray(control.T)
    ordered = np.sort(ref, axis=1)
    # One run-length computation per gene, shared by real and candidate groups.
    ties = np.empty(len(ref), dtype=np.float64)
    for j, row in enumerate(ordered):
        counts = np.diff(np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)])
        ties[j] = np.sum(counts**3 - counts)
    return ordered, ties, np.expm1(ref.mean(axis=1))


def _one_de(group, reference):
    """Vectorized equivalent of pdex 0.1.26 Wilcoxon defaults for one target."""
    from scipy.special import ndtr
    from scipy.stats import mannwhitneyu

    ref, ref_ties, baseline = reference
    target = np.ascontiguousarray(group.T)
    n1, n2 = len(group), ref.shape[1]
    n = n1 + n2
    u, ties = _compiled_ranks()(target, ref, ref_ties)
    # scipy.stats.mannwhitneyu: two-sided, continuity and tie corrections.
    sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1))))
    with np.errstate(divide="ignore"):
        z = (np.maximum(u, n1 * n2 - u) - n1 * n2 / 2 - 0.5) / sd
    p = np.minimum(1.0, 2 * ndtr(-z))
    # SciPy's automatic exact test applies per gene only to small untied samples.
    if min(n1, n2) <= 8:
        for i in np.flatnonzero(ties == 0):
            p[i] = mannwhitneyu(target[i], ref[i], method="exact").pvalue

    # pdex is_log1p=True, exp_post_agg=True, clip_value=20. Only zero
    # denominators/numerators are special; finite ratios are not clipped.
    mu = np.expm1(target.mean(axis=1))
    fc = np.divide(mu, baseline, out=np.full_like(mu, 20.0), where=baseline != 0)
    # pdex inserts Python scalars for zeroes. pandas consequently upcasts
    # the fold-change column before cell-eval takes its log2.
    if np.any(mu == 0) or np.any(baseline == 0):
        fc = fc.astype(np.float64)
    fc[mu == 0] = 1 / 20
    fc[(mu == 0) & (baseline == 0)] = 1
    if not np.isfinite(p).all() or not np.isfinite(fc).all():
        raise ValueError("Non-finite differential expression result")
    return p, fc


def _de(groups, reference, genes, threads):
    import polars as pl
    from scipy.stats import false_discovery_control

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = pool.map(lambda x: _one_de(x, reference), groups.values())
        p, fc = zip(*results, strict=True)
    # Like pdex 0.1.26, correct across ALL target-gene tests in this arm.
    p = np.concatenate(p)
    return pl.DataFrame(
        {
            "target": np.repeat(list(groups), len(genes)),
            "feature": np.tile(genes, len(groups)),
            "fold_change": np.concatenate(fc),
            "p_value": p,
            "fdr": false_discovery_control(p, method="bh"),
        }
    )


def _adata(groups, control, genes):
    import anndata as ad

    blocks = [*groups.values(), control]
    labels = np.repeat([*groups, _CONTROL], [len(x) for x in blocks])
    adata = ad.AnnData(X=np.concatenate(blocks), obs={"gene": labels})
    # cell-eval excludes the target from the PDS distances if its gene is present.
    adata.var_names = np.asarray(genes, dtype=str)
    return adata


def _cell_eval(pop, pred, real, control, genes, dest, threads):
    from cell_eval import MetricsEvaluator, metrics_registry

    # Z and the HepG2 controls do not change between rounds of the same split.
    cache = getattr(pop, "_perturbdiff_de", None)
    if cache is None or cache[0] is not pop.data:
        ref = _reference(control)
        cache = pop._perturbdiff_de = (pop.data, ref, _de(real, ref, genes, threads))
    _, ref, real_de = cache
    evaluator = MetricsEvaluator(
        adata_pred=_adata(pred, control, genes),
        adata_real=_adata(real, control, genes),
        de_pred=_de(pred, ref, genes, threads),
        de_real=real_de,
        control_pert=_CONTROL,
        pert_col="gene",
        num_threads=threads,
        outdir=str(dest),
        # DE was explicitly computed on log1p data above. Never use a
        # heuristic to renormalize model output or convert it to counts.
        allow_discrete=True,
    )
    registered = metrics_registry.list_metrics()
    if set(METRICS[1:]).difference(registered):
        raise ValueError("Incompatible cell-eval registry")
    rows, _ = evaluator.compute(
        skip_metrics=[k for k in registered if k not in METRICS],
        write_csv=False,
        break_on_error=True,
    )
    significant = evaluator.de_comparison.real.filter_to_significant()
    counts = dict(significant.group_by("target").len().iter_rows())
    return rows, counts


def _summarize(rows, counts, pred, real, dest):
    import polars as pl

    if rows.height != len(real) or set(rows["perturbation"]) != set(real):
        raise ValueError("Missing or unexpected cell-eval conditions")
    rows = rows.sort("perturbation")
    names = rows["perturbation"].to_list()
    columns = {
        "perturbation": names,
        "n_real": [len(real[k]) for k in names],
        "n_candidate": [len(pred[k]) for k in names],
        "n_real_de": [counts.get(k, 0) for k in names],
    }
    scores = {"r2": _weighted_r2(pred, real)}
    valid = {"r2": len(names)}
    for key in METRICS[1:]:
        # No real DE genes => no direction/LFC rows, even no column. AUC
        # requires both classes. Constant ranks can also yield NaN. Keep the
        # official zeroes for overlap/precision, skip only undefined values.
        if key not in rows.columns:
            if counts or key not in ("de_direction_match", _LFC):
                raise ValueError(f"Missing cell-eval metric {key}")
            values = [None] * len(names)
        else:
            values = rows[key].to_list()
        clean = []
        for k, v in zip(names, values, strict=True):
            if key == _LFC and counts.get(k, 0) < 2:
                v = None
            if v is not None and np.isnan(v):
                v = None
            if v is not None and not np.isfinite(v):
                raise ValueError(f"Invalid {key} for {k}")
            clean.append(v)
        columns[key] = clean
        defined = [v for v in clean if v is not None]
        if key in {
            "overlap_at_N",
            "precision_at_N",
            "mse",
            "mae",
            *METRICS[-3:],
        } and len(defined) != len(names):
            raise ValueError(f"Incomplete {key}")
        scores[key] = float(np.mean(defined)) if defined else None
        # ES is a single correlation across targets with real DE genes.
        valid[key] = len(counts) if key == _ES and defined else len(defined)
    coverage = {
        "metric": _LFC,
        "valid": valid[_LFC],
        "total": len(names),
        "valid_by_metric": valid,
    }
    pl.DataFrame(columns).write_csv(dest / "results.csv")
    pl.DataFrame([scores]).write_csv(dest / "agg_results.csv")
    (dest / "coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )
    return scores


def evaluate(pop, predictions, dest, round_id, threads):
    """Score X (predictions=None) or outputs with 128 or matched cell counts."""
    data = pop.data
    labels = sorted(data.test)
    genes = np.asarray(data.genes, dtype=str)
    draw = pop.inputs[round_id]
    if threads < 1 or len(labels) < 2 or _CONTROL in labels:
        raise ValueError("Invalid evaluation settings")
    if (
        set(draw) != set(labels)
        or predictions is not None
        and set(predictions) != set(labels)
    ):
        raise ValueError("Mismatched test conditions")
    if len(set(genes)) != len(genes) or data.x.shape[1] != len(genes):
        raise ValueError("Invalid ordered gene list")
    real = {k: data.x[data.test[k]] for k in labels}
    pred = {
        k: data.x[draw[k]] if predictions is None else predictions[k] for k in labels
    }
    control = data.x[data.control]
    for block in (control, *real.values(), *pred.values()):
        if block.ndim != 2 or not len(block) or block.shape[1] != len(genes):
            raise ValueError("Invalid gene-expression matrix")
        if not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError("Invalid log1p values")
    if predictions is not None and not (
        all(len(pred[k]) == getattr(pop, "cells", 128) for k in labels)
        or all(len(pred[k]) == len(real[k]) for k in labels)
    ):
        raise ValueError("Use either fixed or matched cell counts for all targets")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rows, counts = _cell_eval(pop, pred, real, control, genes, dest, threads)
    return _summarize(rows, counts, pred, real, dest)
