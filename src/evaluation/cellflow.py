"""CellFlow Norman benchmark (cellflow_reproducibility, suppl_fig/norman)."""

import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from src.utils.io import atomic_json_save

GROUPS = ("S", "D0", "D1", "D2")
METRICS = tuple(f"{metric}_{group}" for group in GROUPS for metric in ("r2", "e"))
N_PCS = 10


def fit_pca(x, train_rows, valid_rows, test_rows):
    """Fit the evaluation axes using CellFlow's concatenated real cells.

    The 500 held-out controls occur in both validation and test. Within each
    part, AnnData boolean indexing preserves the original order. Directions
    are never used in training. See CellFlow 22a009c, cfp/preprocessing/_pca.py.
    """
    parts = []
    for rows in (train_rows, valid_rows, test_rows):
        indices = np.asarray(rows)
        if (
            indices.ndim != 1
            or not np.issubdtype(indices.dtype, np.integer)
            or not indices.size
            or indices.min() < 0
            or indices.max() >= len(x)
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("Invalid CellFlow PCA indices")
        parts.append(np.sort(indices))
    order = np.concatenate(parts)
    if (
        len(np.unique(order)) != len(x)
        or np.intersect1d(parts[0], np.concatenate(parts[1:])).size
    ):
        raise ValueError("Expected all cells with no training overlap")
    # Match CSR.mean(axis=0) on the float32 AnnData source, then Scanpy's
    # zero_center=False on the explicitly centered, dense matrix.
    centered = np.asarray(x[order], dtype=np.float32)
    centered -= (centered * np.float32(1.0 / len(centered))).sum(axis=0)
    svd = TruncatedSVD(
        n_components=N_PCS,
        algorithm="randomized",
        random_state=0,
        n_iter=5,
        n_oversamples=10,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        svd.fit(centered)
    return np.ascontiguousarray(svd.components_.T)


def _medians(values):
    scores = {}
    for group in GROUPS:
        pairs = [(r2, e) for key, r2, e in values if key == group]
        if not pairs or not np.isfinite(pairs).all():
            raise ValueError(f"Missing or non-finite scores for {group}")
        r2, energy = np.median(pairs, axis=0)
        scores[f"r2_{group}"] = float(r2)
        scores[f"e_{group}"] = float(energy)
    return scores


def pooled_scores(paths):
    """Pool condition scores across splits for one round and model seed."""
    values = []
    for path in paths:
        with Path(path).open(newline="") as f:
            seen = set()
            for row in csv.DictReader(f):
                label, group = row["condition"], row["group"]
                if label in seen or group not in GROUPS:
                    raise ValueError(f"Invalid CellFlow condition in {path}")
                seen.add(label)
                values.append((group, float(row["r2"]), float(row["e"])))
            if not seen:
                raise ValueError(f"No conditions in {path}")
    return _medians(values)


def evaluate(pop, predictions, dest, round_id, *, target_cells=None):
    """Write one score per test condition and the within-split medians."""
    data, draw = pop.data, pop.inputs[round_id]
    labels = sorted(data.test)
    pca = np.asarray(data.pca)
    if (
        list(draw) != labels
        or set(data.groups) != set(labels)
        or set(data.groups.values()) != set(GROUPS)
        or pca.shape != (data.x.shape[1], N_PCS)
        or not np.isfinite(pca).all()
    ):
        raise ValueError("Inconsistent CellFlow conditions, groups or PCA")
    if isinstance(predictions, dict):
        if (
            not isinstance(target_cells, int)
            or target_cells <= 0
            or set(predictions) != set(labels)
            or any(
                not isinstance(values, np.ndarray)
                or values.shape != (target_cells, data.x.shape[1])
                or not np.isfinite(values).all()
                for values in predictions.values()
            )
        ):
            raise ValueError("Invalid pooled CellFlow predictions")
        predictions = [predictions[k] for k in labels]
    elif predictions is not None and (
        predictions.shape != (len(labels), pop.cells, data.x.shape[1])
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid CellFlow predictions")

    rows = []
    for i, label in enumerate(labels):
        real = data.x[data.test[label]]
        pred = data.x[draw[label]] if predictions is None else predictions[i]
        target = real.mean(axis=0, dtype=np.float64)
        estimate = pred.mean(axis=0, dtype=np.float64)
        r2 = float(r2_score(target, estimate))
        # The reference implementation averages squared Euclidean distances
        # including the diagonal. Both within-group variances and the common
        # PCA origin cancel, leaving twice the squared projected mean shift.
        shift = (estimate - target) @ pca
        energy = float(2 * (shift @ shift))
        rows.append((label, data.groups[label], len(pred), len(real), r2, energy))

    scores = _medians([(r[1], r[-2], r[-1]) for r in rows])
    with (dest / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["condition", "group", "candidate_cells", "reference_cells", "r2", "e"]
        )
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS)
        writer.writeheader()
        writer.writerow(scores)
    atomic_json_save({"valid": len(rows), "total": len(labels)}, dest / "coverage.json")
    return scores
