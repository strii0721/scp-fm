"""Norman double-perturbation scores on the three biolord test subgroups."""

import csv

import numpy as np

from src.utils.io import atomic_json_save

GROUPS = ("D0", "D1", "D2")
METRICS = tuple(f"relative_mse_de_{g}" for g in GROUPS)


def evaluate(pop, predictions, dest, reference_mse, round_id):
    """Normalize the condition-average DE MSE within each split and subgroup."""
    data, draw = pop.data, pop.inputs[round_id]
    labels = sorted(data.test)
    if list(draw) != labels or len(data.eval_genes) != len(labels):
        raise ValueError("Inconsistent order of Norman test conditions")
    if set(data.groups) != set(labels) or set(data.groups.values()) != set(GROUPS):
        raise ValueError("Expected all three double-perturbation subgroups")
    if set(reference_mse) != set(GROUPS) or any(
        not np.isfinite(value) or value <= 0 for value in reference_mse.values()
    ):
        raise ValueError("Expected a positive no-perturbation MSE per subgroup")
    if isinstance(predictions, dict):
        if set(predictions) != set(labels) or any(
            not isinstance(values, np.ndarray)
            or values.shape != (len(data.test[k]), data.x.shape[1])
            or not np.isfinite(values).all()
            for k, values in predictions.items()
        ):
            raise ValueError("Invalid pooled predictions for measured cell counts")
        predictions = [predictions[k] for k in labels]
    elif predictions is not None and (
        predictions.shape != (len(labels), pop.cells, data.x.shape[1])
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid Norman predictions")

    rows = []
    errors = {g: [] for g in GROUPS}
    for i, (label, genes) in enumerate(zip(labels, data.eval_genes, strict=True)):
        group = data.groups[label]
        actual = data.x[np.ix_(data.test[label], genes)]
        candidate = (
            data.x[np.ix_(draw[label], genes)]
            if predictions is None
            else predictions[i][:, genes]
        )
        delta = candidate.mean(axis=0, dtype=np.float64) - actual.mean(
            axis=0, dtype=np.float64
        )
        mse = float(np.mean(delta**2))
        if not np.isfinite(mse):
            raise ValueError(f"Non-finite mean squared error for {label}")
        errors[group].append(mse)
        rows.append((label, group, len(candidate), len(actual), mse))

    # Each condition contributes equally, even when cell counts differ.
    means = {g: float(np.mean(errors[g])) for g in GROUPS}
    scores = {
        key: means[g] / reference_mse[g] for g, key in zip(GROUPS, METRICS, strict=True)
    }
    with (dest / "results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["condition", "group", "candidate_cells", "reference_cells", "mse_de"]
        )
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["group", "conditions", "mse_de", "no_perturb_mse_de", "relative_mse_de"]
        )
        for g, key in zip(GROUPS, METRICS, strict=True):
            writer.writerow(
                (g, len(errors[g]), means[g], reference_mse[g], scores[key])
            )
    atomic_json_save({"valid": len(rows), "total": len(labels)}, dest / "coverage.json")
    return scores
