"""Paired errors in a common coordinate system within each split and seed."""

from collections import defaultdict
from itertools import product

import numpy as np

from src.review.epsilon.shared import rows, save


def _squared(x):
    return np.einsum("ij,ij->i", x, x)


def r2_scores(truth, estimate):
    sst = _squared(truth - truth.mean(axis=1, keepdims=True))
    if np.any(sst <= 0):
        raise ValueError("Constant gene expression in scoring target")
    return 1 - _squared(estimate - truth) / sst


def score_population(split, seed, names, groups, baseline, reference, predictions, *, axes=None):
    """All inputs here are means. Center across conditions only within a split.

    With axes=None the coordinates are already the selected training projections.
    Otherwise compute CellFlow metrics from the full gene means as well.
    """
    truth = np.asarray(reference, dtype=np.float64)
    control = np.asarray(baseline, dtype=np.float64)
    if (
        truth.ndim != 2
        or control.shape != truth.shape[1:]
        or len(names) != len(truth)
        or len(set(names)) != len(names)
        or set(names) != set(groups)
    ):
        raise ValueError("Inconsistent test conditions or coordinate spaces")
    delta = truth - control
    centered = delta - delta.mean(0)
    base = _squared(delta)
    base_c = _squared(centered)
    if not np.isfinite(delta).all() or min(base.sum(), base_c.sum()) <= 0:
        raise ValueError("Degenerate reference group")
    if axes is not None and (axes.shape != (truth.shape[1], 10) or not np.isfinite(axes).all()):
        raise ValueError("Missing CellFlow scoring axes")
    result = []
    for method, value in predictions.items():
        pred = np.asarray(value, dtype=np.float64)
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid output for {method}")
        response = pred - control
        error = pred - truth
        metrics = {
            "sse": _squared(error),
            "control_sse": base,
            "centered_sse": _squared(response - response.mean(0) - centered),
            "control_centered_sse": base_c,
        }
        if axes is not None:
            metrics.update(r2=r2_scores(truth, pred), energy=2 * _squared(error @ axes))
        for i, label in enumerate(names):
            result.append(
                dict(
                    split=split,
                    seed=seed,
                    condition=label,
                    group=groups[label],
                    method=method,
                    **{k: float(v[i]) for k, v in metrics.items()},
                )
            )
    return result


def pooled_scores(records):
    """Combine squared errors before division. Give each condition record one vote."""

    def a(name):
        return np.array([r[name] for r in records], dtype=float)

    def ratio(key, ref):
        total = a(ref).sum()
        if total <= 0:
            raise ValueError(f"Zero denominator: {ref}")
        return float(a(key).sum() / total)

    metrics = dict(
        q=ratio("sse", "control_sse"),
        qc=ratio("centered_sse", "control_centered_sse"),
        wins=float(np.mean(a("sse") < a("control_sse"))),
    )
    for group in ("S", "D0", "D1", "D2"):
        chosen = [r for r in records if r["group"] == group]
        if not chosen:
            raise ValueError(f"Missing test group {group}")
        metrics[f"q_{group}"] = sum(r["sse"] for r in chosen) / sum(
            r["control_sse"] for r in chosen
        )
        if "r2" in records[0]:
            for key in ("r2", "energy"):
                metrics[f"{key}_{group}"] = float(np.median([r[key] for r in chosen]))
    if "r2" in records[0]:
        for key in ("r2", "energy"):
            metrics[key] = float(np.median(a(key)))
    return metrics


def summarize(records, expected, seeds, methods, fixed, out):
    """Check exact split/condition coverage separately for every arm."""
    by_method = defaultdict(list)
    for row in records:
        by_method[row["method"], row["seed"]].append(row)
    wanted = {(m, 0) for m in fixed} | set(product(methods, seeds))
    if set(by_method) != wanted:
        raise ValueError("Mismatch in methods or seeds")
    summary, pooled = [], []
    for method in (*methods, *fixed):
        averages = []
        for seed in (0,) if method in fixed else seeds:
            table = by_method[method, seed]
            if (
                len(table) != len(expected)
                or {(r["split"], r["condition"]): r["group"] for r in table} != expected
            ):
                raise ValueError("Incomplete, duplicated or mislabeled test records")
            scores = pooled_scores(table)
            averages.append(scores)
            pooled.append(dict(method=method, seed=seed, **scores))
        summary.append(
            dict(
                method=method,
                **{key: float(np.mean([t[key] for t in averages])) for key in averages[0]},
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    rows(out / "condition_scores.csv", records)
    rows(out / "seeds.csv", pooled)
    rows(out / "results.csv", summary)
    save(out / "results.json", dict(conditions=len(expected), results=summary))
    for line in summary:
        print(line, flush=True)
    return summary
