"""biolord Adamson relative mean squared error, using per-condition DE genes."""

import csv

import numpy as np

from src.utils.io import atomic_json_save

METRICS = ("relative_mse_de",)


def evaluate(pop, predictions, dest, reference_mse, round_id):
    """Average over genes, then conditions, then normalize within this split."""
    data, draw = pop.data, pop.inputs[round_id]
    labels = sorted(data.test)
    if list(draw) != labels or len(data.eval_genes) != len(labels):
        raise ValueError("Inconsistent order of test conditions")
    if not np.isfinite(reference_mse) or reference_mse <= 0:
        raise ValueError("Expected positive no-perturbation MSE")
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
        raise ValueError("Invalid Adamson predictions")

    rows = []
    for i, (label, genes) in enumerate(zip(labels, data.eval_genes, strict=True)):
        actual = data.x[np.ix_(data.test[label], genes)]
        candidate = (
            data.x[np.ix_(draw[label], genes)]
            if predictions is None
            else predictions[i][:, genes]
        )
        delta = candidate.mean(axis=0, dtype=np.float64) - actual.mean(
            axis=0, dtype=np.float64
        )
        rows.append((label, len(candidate), len(actual), float(np.mean(delta**2))))
    mse = float(np.mean([r[-1] for r in rows]))
    if not np.isfinite(mse):
        raise ValueError("Non-finite mean squared error")
    scores = {METRICS[0]: mse / reference_mse}
    with (dest / "results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "candidate_cells", "reference_cells", "mse_de"])
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mse_de", "no_perturb_mse_de", *METRICS])
        writer.writerow([mse, reference_mse, *scores.values()])
    atomic_json_save({"valid": len(rows), "total": len(labels)}, dest / "coverage.json")
    return scores
