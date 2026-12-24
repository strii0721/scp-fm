"""PerturbNet Norman R² for all genes and for 50 condition-specific DE genes."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

from src.utils.io import atomic_json_save

METRICS = ("median_r2_all", "mean_r2_all", "median_r2_50", "mean_r2_50")
N_DE = 50


def _profile(log_expression):
    """Follow NormalizedRevisionRSquare.calculate_r_square on one gene set."""
    x = np.asarray(log_expression, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative log expression")
    # Nonnegative counts sum to zero iff the maximum log expression is zero.
    maximum = x.max(axis=1, keepdims=True)
    keep = maximum[:, 0] > 0
    if not keep.any():
        raise ValueError("No positive cells for the selected genes")
    if not keep.all():
        x, maximum = x[keep], maximum[keep]
    # expm1(x) * exp(-maximum) preserves within-row ratios without overflowing.
    # Subsetting genes must precede this normalization, even for real cells.
    abundance = np.exp(x - maximum) * (-np.expm1(-x))
    abundance /= abundance.sum(axis=1, keepdims=True)
    np.log1p(abundance * 1e4, out=abundance)
    return abundance.mean(axis=0), len(x)


def _summarize(values):
    if not values:
        raise ValueError("No PerturbNet condition scores")
    scores = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scores).all() or (scores > 1).any():
        raise ValueError("Invalid PerturbNet R²")
    return {
        "median_r2_all": float(np.median(scores[:, 0])),
        "mean_r2_all": float(scores[:, 0].mean()),
        "median_r2_50": float(np.median(scores[:, 1])),
        "mean_r2_50": float(scores[:, 1].mean()),
    }


def pooled_scores(paths, table4_only=True):
    """Use each (split, condition) once, pooling splits before taking medians."""
    values = []
    for path in paths:
        with Path(path).open(newline="") as f:
            seen = set()
            start = len(values)
            for row in csv.DictReader(f):
                label, flag = row["condition"], row["in_table4"]
                if not label or label in seen or flag not in ("0", "1"):
                    raise ValueError(f"Invalid PerturbNet condition in {path}")
                seen.add(label)
                if not table4_only or flag == "1":
                    values.append((float(row["r2_all"]), float(row["r2_50"])))
            if len(values) == start:
                raise ValueError(f"No eligible conditions in {path}")
    return _summarize(values)


def evaluate(pop, predictions, dest, round_id):
    """Score every test condition, aggregating the published Table 4 subset."""
    data, draw = pop.data, pop.inputs[round_id]
    labels = sorted(data.test)
    genes = np.asarray(data.eval_genes)
    if (
        list(draw) != labels
        or not data.table4
        or not set(data.table4).issubset(labels)
        or genes.shape != (len(labels), N_DE)
        or not np.issubdtype(genes.dtype, np.integer)
        or (genes < 0).any()
        or (genes >= data.x.shape[1]).any()
        or any(len(np.unique(g)) != N_DE for g in genes)
    ):
        raise ValueError("Inconsistent PerturbNet conditions or DE genes")
    if isinstance(predictions, dict):
        if set(predictions) != set(labels) or any(
            not isinstance(values, np.ndarray)
            or values.shape != (len(data.test[k]), data.x.shape[1])
            for k, values in predictions.items()
        ):
            raise ValueError("Invalid pooled PerturbNet predictions")
        predictions = [predictions[k] for k in labels]
    elif predictions is not None and predictions.shape != (
        len(labels),
        pop.cells,
        data.x.shape[1],
    ):
        raise ValueError("Invalid PerturbNet predictions")

    rows = []
    for i, label in enumerate(labels):
        real = data.x[data.test[label]]
        pred = data.x[draw[label]] if predictions is None else predictions[i]
        if len(real) > 1000:
            raise ValueError(f"Uncapped PerturbNet reference for {label}")
        try:
            target, n_real = _profile(real)
            estimate, n_pred = _profile(pred)
            target_de, n_real_de = _profile(real[:, genes[i]])
            estimate_de, n_pred_de = _profile(pred[:, genes[i]])
        except ValueError as exc:
            raise ValueError(f"PerturbNet condition {label}: {exc}") from exc
        rows.append(
            (
                label,
                int(label in data.table4),
                len(pred),
                len(real),
                n_pred,
                n_real,
                n_pred_de,
                n_real_de,
                float(r2_score(target, estimate)),
                float(r2_score(target_de, estimate_de)),
            )
        )
    scores = _summarize([r[-2:] for r in rows if r[1]])
    with (dest / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "condition",
                "in_table4",
                "candidate_cells",
                "reference_cells",
                "candidate_used_all",
                "reference_used_all",
                "candidate_used_50",
                "reference_used_50",
                "r2_all",
                "r2_50",
            ]
        )
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS)
        writer.writeheader()
        writer.writerow(scores)
    atomic_json_save(
        {"valid": len(rows), "total": len(rows), "table4": len(data.table4)},
        dest / "coverage.json",
    )
    return scores
