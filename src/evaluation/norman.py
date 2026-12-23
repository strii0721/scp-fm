"""Score one Norman split on the same expression columns as scDFM."""

from pathlib import Path

import numpy as np

METRICS = (
    "l2",
    "mse",
    "mae",
    "de_spearman_sig",
    "pearson_delta",
    "discrimination_score_l1",
)
_CELL_METRICS = METRICS[1:]


def _cell_eval(pred, real, control, output, threads):
    import anndata as ad
    from cell_eval import MetricsEvaluator, metrics_registry

    def adata(groups):
        # scDFM uses anonymous gene columns and identical observed controls.
        names = ["control", *sorted(groups)]
        blocks = [control, *(groups[name] for name in names[1:])]
        labels = np.repeat(names, [len(block) for block in blocks])
        return ad.AnnData(X=np.concatenate(blocks), obs={"perturbation": labels})

    evaluator = MetricsEvaluator(
        adata_pred=adata(pred),
        adata_real=adata(real),
        control_pert="control",
        pert_col="perturbation",
        num_threads=threads,
        outdir=str(output),
    )
    # cell-eval writes results.csv and agg_results.csv in outdir.
    rows, summary = evaluator.compute(
        skip_metrics=[
            m for m in metrics_registry.list_metrics() if m not in _CELL_METRICS
        ],
        break_on_error=True,
    )
    return rows.to_dicts(), summary.to_dicts()


def _scores(row):
    values = {}
    for name in _CELL_METRICS:
        value = row.get(name)
        if value is None or not np.isfinite(value):
            raise ValueError(f"Missing or non-finite {name} in cell-eval results")
        if name in ("mae", "mse"):
            valid = value >= 0
        elif name == "discrimination_score_l1":
            valid = 0 <= value <= 1
        else:
            valid = abs(value) <= 1 + 1e-12
        if not valid:
            raise ValueError(f"Invalid cell-eval score: {name}={value}")
        values[name] = float(value)
    return values


def evaluate(
    pred: dict[str, np.ndarray],
    real: dict[str, np.ndarray],
    control: np.ndarray,
    output: Path,
    threads: int,
) -> dict[str, float]:
    """Score all conditions together. The inputs must share gene order and scale."""
    if not pred or pred.keys() != real.keys() or "control" in pred:
        raise ValueError("Expected matching non-control perturbations")
    if threads < 1:
        raise ValueError("Expected positive thread count")
    if control.ndim != 2 or not control.size:
        raise ValueError("Expected a non-empty control matrix")
    genes = control.shape[1]
    for group in ({"control": control}, pred, real):
        for label, x in group.items():
            if x.ndim != 2 or x.shape[1] != genes or not len(x):
                raise ValueError(f"Invalid expression matrix for {label}: {x.shape}")
            if group is pred and len(x) != 128:
                raise ValueError(f"Expected 128 generated cells for {label}")
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError(f"Invalid expression values for {label}")

    rows, summary = _cell_eval(pred, real, control, output, threads)
    if len(rows) != len(pred) or {r.get("perturbation") for r in rows} != pred.keys():
        raise ValueError("Unexpected or missing perturbations in cell-eval results")
    means = [r for r in summary if r.get("statistic") == "mean"]
    if len(means) != 1:
        raise ValueError("Expected one mean row in cell-eval summary")
    scores = _scores(means[0])
    per_condition = [_scores(row) for row in rows]
    for name, value in scores.items():
        if not np.isclose(value, np.mean([r[name] for r in per_condition])):
            raise ValueError(f"Inconsistent cell-eval mean for {name}")

    # For each condition, cell-eval MSE is the squared distance of the two
    # mean expression vectors divided by the gene count (scDFM, Eq. 15).
    l2 = np.mean([np.sqrt(genes * r["mse"]) for r in per_condition])
    return {"l2": float(l2), **scores}
