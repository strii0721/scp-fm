"""Evaluate PopPert recovery by held-out condition, then average defined scores.

Distances follow whd1125/PopPert f112db1, tools/compute_de_emd.py.
Appendix C excludes controls from the perturbation averages.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA

from src.evaluation.poppert_cell import cell_scores

METRICS = (
    "overlap_at_100",
    "overlap_at_200",
    "pr_auc",
    "pearson_delta",
    "emd",
    "energy_distance",
    "mae",
    "mse",
)


def _emd(a, b):
    """Mean over genes of exact empirical W1, with unequal population sizes.

    Use a common grid of quantile breakpoints. Each interval contributes
    its width times the absolute difference of the two order statistics.
    """
    n, m = len(a), len(b)
    cuts = np.union1d(np.arange(n + 1) * m, np.arange(m + 1) * n)
    ix, iy = cuts[:-1] // m, cuts[:-1] // n
    weights = np.diff(cuts) / (n * m)
    total = 0.0
    for j in range(0, a.shape[1], 256):
        x = np.sort(a[:, j : j + 256], axis=0)
        y = np.sort(b[:, j : j + 256], axis=0)
        total += float(weights @ np.abs(x[ix] - y[iy]).sum(axis=1))
    return total / a.shape[1]


def _subsample(x):
    if len(x) <= 2000:
        return x
    return x[np.random.default_rng(42).choice(len(x), size=2000, replace=False)]


def _energy(a, b):
    """Use off-diagonal within-group means as in the released evaluation code."""
    a, b = _subsample(a), _subsample(b)
    joint = np.vstack((a, b))
    n = min(100, min(joint.shape) - 1)
    z = PCA(n_components=n, random_state=42).fit_transform(joint)
    x, y = z[: len(a)], z[len(a) :]
    return float(2 * cdist(x, y).mean() - pdist(x).mean() - pdist(y).mean())


def _distances(a, b):
    if min(len(a), len(b)) < 5:
        return {"emd": None, "energy_distance": None}
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return {"emd": _emd(a, b), "energy_distance": _energy(a, b)}


def evaluate(pop, predictions, dest, round_id, *, target_cells=None):
    data = pop.data
    draw = pop.inputs[round_id]
    labels = sorted(data.test)
    if (
        not labels
        or set(draw) != set(data.test)
        or set(data.groups) != set(labels)
        or len(set(data.groups.values())) != 1
    ):
        raise ValueError("PopPert needs one complete test set")
    if len(set(data.genes)) != data.x.shape[1] or len(data.genes) != data.x.shape[1]:
        raise ValueError("Invalid PopPert gene list")
    group = data.groups[labels[0]]
    if predictions is None:
        pred = {k: data.x[draw[k]] for k in labels}
    else:
        # Pooled outputs can exceed both the encoder batch size and the
        # number of measured cells. Preserve labels without stacking a copy.
        if isinstance(predictions, dict):
            if predictions.keys() != data.test.keys() or target_cells is None:
                raise ValueError("Invalid PopPert pooled conditions or size")
            pred = {k: predictions[k] for k in labels}
            size = target_cells
        else:
            if not isinstance(predictions, np.ndarray) or predictions.shape != (
                len(draw),
                pop.cells,
                len(data.genes),
            ):
                raise ValueError("Invalid PopPert reconstructions")
            by_label = dict(zip(draw, predictions, strict=True))
            pred = {k: by_label[k] for k in labels}
            size = pop.cells
        if any(
            not isinstance(x, np.ndarray)
            or x.shape != (size, len(data.genes))
            or not np.isfinite(x).all()
            or np.any(x < 0)
            for x in pred.values()
        ):
            raise ValueError("Invalid PopPert reconstructions")
    real = {k: data.x[data.test[k]] for k in labels}
    control = data.x[data.control]
    threads = pop.evaluation_threads
    scores = cell_scores(pop, pred, real, control, threads=threads)
    if set(scores) != set(labels):
        raise ValueError("Incomplete cell-eval output")

    # Only complete X=Z inputs can be reused across draws. Generated populations
    # always receive fresh noise, even when the encoder input was identical.
    if not hasattr(pop, "_same_input_distances"):
        pop._same_input_distances = {}

    def per_condition(k):
        fixed = predictions is None and np.array_equal(draw[k], data.test[k])
        if fixed and k in pop._same_input_distances:
            return pop._same_input_distances[k]
        measures = _distances(pred[k], real[k])
        if fixed:
            pop._same_input_distances[k] = measures
        return measures

    with ThreadPoolExecutor(max_workers=threads) as pool:
        distances = list(pool.map(per_condition, labels))

    rows = []
    for k, dist in zip(labels, distances, strict=True):
        row = {
            "condition": k,
            "group": group,
            "n_candidate": len(pred[k]),
            "n_real": len(real[k]),
        }
        vals = {**scores[k], **dist}
        for metric in METRICS:
            value = vals[metric]
            if value is not None and not np.isfinite(value):
                raise ValueError(f"Nonfinite {metric} for {k}")
            row[metric] = value
        rows.append(row)
    counts = {}
    means = {}
    for key in METRICS:
        defined = [row[key] for row in rows if row[key] is not None]
        counts[key] = len(defined)
        means[key] = float(np.mean(defined)) if defined else None
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", *METRICS])
        writer.writeheader()
        writer.writerow({"group": group, **means})
    coverage = {
        "metric": "pr_auc",
        "valid": counts["pr_auc"],
        "total": len(labels),
        "valid_by_metric": counts,
    }
    (dest / "coverage.json").write_text(json.dumps(coverage, indent=2))
    return {group: means}
