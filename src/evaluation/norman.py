"""Score one Norman split on the same expression columns as scDFM."""

from pathlib import Path

import numpy as np

from src.utils.io import atomic_json_save

_DE = "de_spearman_lfc_sig"

METRICS = (
    "l2",
    "mse",
    "mae",
    _DE,
    "pearson_delta",
    "discrimination_score_l1",
)
_CELL_METRICS = (*METRICS[1:], "de_spearman_sig")


def _missing_de(comparison, labels):
    """Recognize undefined ranks even when cell-eval omits a row or returns zero."""
    import polars as pl

    real, pred = comparison.real, comparison.pred
    keys = [real.target_col, real.feature_col]
    fc = real.fold_change_col
    # Use exactly the same significant genes and matched features as
    # cell-eval 0.5.42 DESpearmanLFC. No filter is applied to predicted genes.
    significant = real.filter_to_significant().select(*keys, fc)
    pairs = significant.join(pred.data.select(*keys, fc), on=keys, how="left")
    counts = pairs.group_by(real.target_col).agg(
        pl.len(),
        pl.col(fc).n_unique(),
        pl.col(fc + "_right").n_unique(),
        pl.col(fc).is_finite().fill_null(False).all().alias("real_ok"),
        pl.col(fc + "_right").is_finite().fill_null(False).all().alias("pred_ok"),
    )
    missing = dict.fromkeys(labels, "no_significant_real_genes")
    for label, n, observed, generated, real_ok, pred_ok in counts.iter_rows():
        if n < 2:
            missing[label] = "one_significant_real_gene"
        elif not (real_ok and pred_ok):
            missing[label] = "missing_or_nonfinite_fold_change"
        elif observed < 2:
            missing[label] = "constant_real_fold_change"
        elif generated < 2:
            missing[label] = "constant_predicted_fold_change"
        else:
            del missing[label]
    return missing


def _cell_eval(pred, real, control, output, threads):
    import anndata as ad
    import polars as pl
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
    rows, _ = evaluator.compute(
        skip_metrics=[
            m for m in metrics_registry.list_metrics() if m not in _CELL_METRICS
        ],
        write_csv=False,
        break_on_error=True,
    )
    # In 0.5.42 a condition without significant genes has no DE result. If
    # this applies to every condition, even the column is absent. Constant
    # ranks instead produce NaN, which Polars describe() does not skip.
    missing = _missing_de(evaluator.de_comparison, real)
    values = []
    for row in rows.iter_rows(named=True):
        label = row["perturbation"]
        value = row.get(_DE)
        if label in missing:
            value = None
        elif value is None or np.isnan(value):
            missing[label] = "undefined_correlation"
            value = None
        values.append(value)
    rows = rows.with_columns(pl.Series(_DE, values, dtype=pl.Float64))
    summary = rows.drop("perturbation").describe()
    rows.write_csv(output / "results.csv")
    summary.write_csv(output / "agg_results.csv")
    return rows.to_dicts(), summary.to_dicts(), missing


def _scores(row):
    values = {}
    for name in METRICS[1:]:
        value = row.get(name)
        if name == _DE and name in row and value is None:
            values[name] = None
            continue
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
) -> dict[str, float | None]:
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
            if group is pred and len(x) > 128:
                raise ValueError(f"Expected at most 128 cells for {label}")
            if not np.isfinite(x).all() or (x < 0).any():
                raise ValueError(f"Invalid expression values for {label}")

    rows, summary, missing = _cell_eval(pred, real, control, output, threads)
    if len(rows) != len(pred) or {r.get("perturbation") for r in rows} != pred.keys():
        raise ValueError("Unexpected or missing perturbations in cell-eval results")
    means = [r for r in summary if r.get("statistic") == "mean"]
    if len(means) != 1:
        raise ValueError("Expected one mean row in cell-eval summary")
    scores = _scores(means[0])
    per_condition = [_scores(row) for row in rows]
    if {r["perturbation"] for r in rows if r[_DE] is None} != set(missing):
        raise ValueError("Inconsistent DE coverage")
    for name, value in scores.items():
        valid = [r[name] for r in per_condition if r[name] is not None]
        if not valid and value is None:
            continue
        if not valid or value is None or not np.isclose(value, np.mean(valid)):
            raise ValueError(f"Inconsistent cell-eval mean for {name}")

    atomic_json_save(
        {
            "metric": _DE,
            "total": len(rows),
            "valid": len(rows) - len(missing),
            "missing": missing,
        },
        output / "coverage.json",
    )
    # For each condition, cell-eval MSE is the squared distance of the two
    # mean expression vectors divided by the gene count (scDFM, Eq. 15).
    l2 = np.mean([np.sqrt(genes * r["mse"]) for r in per_condition])
    return {"l2": float(l2), **scores}
