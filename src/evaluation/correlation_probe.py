"""Matched and cross-condition errors for predicting correlations from frozen encodings."""

from pathlib import Path

import numpy as np

from src.evaluation.pop_fm_eval import features
from src.evaluation.pop_stats import group_average

FIELDS = ("e_x", "e_x_other", "e_y", "e_y_other")
IDENTITY = ("source", "case", "line", "condition", "seed", "repeat")


def _errors(predictions, target):
    """Compare every condition's predictions to one target at the same repeat index."""
    # Use the same upper-triangle order and constant-gene mask as EXP_002.
    ref = features(
        target, {"selected": np.arange(target.shape[-1])}, metrics=("corr_rmse",)
    )
    counts = ref["pairs"].sum(axis=1)
    squared = (predictions - ref["corr"]) ** 2
    sums = (squared * ref["pairs"]).sum(axis=-1)
    # Empty targets will be skipped independently for X and Y by evaluate.
    return counts, np.sqrt(sums / np.maximum(counts, 1))


def evaluate(*, predictions, x, y, labels, case, seed, line, source) -> list[dict]:
    """Evaluate one source, fold, cell line and training seed.

    x and y have axes (condition, repeat, cell, selected gene). predictions
    has axes (condition, repeat, gene pair), always predicted from x.
    """
    labels = list(map(str, labels))
    if x.ndim != 4 or x.shape != y.shape:
        raise ValueError("Expected aligned X and Y populations")
    n, repeats, cells, genes = x.shape
    if n < 2 or len(labels) != n or len(set(labels)) != n:
        raise ValueError("Need at least two distinct conditions with matching labels")
    if (
        repeats < 1
        or min(cells, genes) < 2
        or predictions.shape != (n, repeats, genes * (genes - 1) // 2)
    ):
        raise ValueError("Invalid population or upper-triangle prediction shape")
    if any(not np.isfinite(a).all() for a in (predictions, x, y)):
        raise ValueError("Non-finite prediction or expression")
    rows = []
    for i, label in enumerate(labels):
        other = [j for j in range(n) if j != i]
        nx, ex = _errors(predictions, x[i])
        ny, ey = _errors(predictions, y[i])
        for r in range(repeats):
            rows.append(
                {
                    "source": source,
                    "case": case,
                    "seed": int(seed),
                    "line": line,
                    "condition": label,
                    "repeat": r,
                    "valid_x": int(nx[r]),
                    "valid_y": int(ny[r]),
                    "e_x": float(ex[i, r]) if nx[r] else None,
                    "e_x_other": float(ex[other, r].mean()) if nx[r] else None,
                    "e_y": float(ey[i, r]) if ny[r] else None,
                    "e_y_other": float(ey[other, r].mean()) if ny[r] else None,
                    "others": [
                        {
                            "condition": labels[j],
                            "e_x": float(ex[j, r]) if nx[r] else None,
                            "e_y": float(ey[j, r]) if ny[r] else None,
                        }
                        for j in other
                    ],
                }
            )
    return rows


def summarize(rows, dest: Path) -> list[dict]:
    """Average repeats, seeds, conditions within lines, and finally cell lines."""
    from src.cli.eval_pop_fm import write_csv

    def identity(row):
        return tuple(row[k] for k in IDENTITY)

    rows = sorted(rows, key=identity)
    if not rows or len({identity(row) for row in rows}) != len(rows):
        raise ValueError("Expected nonempty, unique probe draws")
    comparisons = []
    draws = []
    for row in rows:
        if any(row[k] is not None and not np.isfinite(row[k]) for k in FIELDS):
            raise ValueError("Non-finite probe error")
        draws.append({k: v for k, v in row.items() if k != "others"})
        for other in row["others"]:
            comparisons.append(
                {
                    **{k: row[k] for k in IDENTITY},
                    "other_condition": other["condition"],
                    "e_x": other["e_x"],
                    "e_y": other["e_y"],
                }
            )
    seeds = group_average(
        draws, ["source", "case", "line", "condition", "seed"], FIELDS
    )
    conditions = group_average(seeds, ["source", "case", "line", "condition"], FIELDS)
    # Pool all conditions from the held-out folds before taking a cell line mean.
    lines = group_average(conditions, ["source", "line"], FIELDS)
    metrics = group_average(lines, ["source"], FIELDS)
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("draws", draws),
        ("other_conditions", comparisons),
        ("seeds", seeds),
        ("conditions", conditions),
        ("cell_lines", lines),
        ("metrics", metrics),
    ):
        write_csv(dest / f"{name}.csv", records)
    return metrics
