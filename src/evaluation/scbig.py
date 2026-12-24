"""scBIG point and biological response scores on observed expression means.

Reference: ttruan2426-dot/scBIG, commit 5659ce9,
scbig/experiments/train_norman_additive.py, lines 454–681 and 788–858.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import pearsonr, spearmanr

METRICS = (
    "rho_delta",
    "rho_delta_de",
    "acc_delta",
    "acc_delta_de",
    "des",
    "pds",
    "l2",
    "mse",
    "mae",
)


def _rank_pvalues(groups, controls):
    """Two-sided scipy.stats.ranksums per condition and gene, without tie correction.

    The U statistic sums, for each observed value, the control count below
    the value plus half the count tied with it. Reuse the same ordered
    controls for every condition. scBIG skips pairs of constant genes.
    """
    sizes = np.array([len(x) for x in groups], dtype=np.float64)
    m = len(controls)
    start = np.cumsum([0, *(len(x) for x in groups[:-1])])
    sd = np.sqrt(sizes * m * (sizes + m + 1.0) / 12.0)
    pvalues = np.empty((len(groups), controls.shape[1]))
    # Work in bounded column blocks, avoiding a materialized test-by-control matrix.
    for i in range(0, controls.shape[1], 64):
        part = slice(i, i + 64)
        ctrl = np.ascontiguousarray(controls[:, part].T)
        test = np.concatenate([group[:, part].T for group in groups], axis=1)
        for j, (x, y) in enumerate(zip(test, ctrl, strict=True), i):
            ref = np.sort(y)
            ranks = np.searchsorted(ref, x) + np.searchsorted(ref, x, side="right")
            u = np.add.reduceat(ranks, start) / 2.0
            z = (u - sizes * m / 2.0) / sd
            pvalues[:, j] = 2 * ndtr(-np.abs(z))
            if np.std(y) == 0:
                for k, group in enumerate(groups):
                    if np.std(group[:, j]) == 0:
                        pvalues[k, j] = 1.0
    return pvalues


def _reference(pop, labels):
    data = pop.data
    cache = getattr(pop, "_scbig_reference", None)
    if cache is not None and cache[0] is data and cache[1] == labels:
        return cache[2]
    controls = data.x[data.control]
    observed = [data.x[data.test[k]] for k in labels]
    if not len(controls) or any(len(x) == 0 for x in observed):
        raise ValueError("Expected measured controls and test cells")
    control_mean = controls.mean(axis=0)
    true = np.stack([x.mean(axis=0) for x in observed])
    if not np.isfinite(true).all() or not np.isfinite(control_mean).all():
        raise ValueError("Nonfinite measured scBIG expression")
    pvals = _rank_pvalues(observed, controls)
    # Bonferroni within each condition over the complete gene list.
    significant = [np.flatnonzero(row * len(row) < 0.05) for row in pvals]
    ref = (control_mean, true, significant)
    pop._scbig_reference = (data, labels, ref)
    return ref


def _pds(labels, genes, pred, true):
    """Rank every query against ALL test conditions before nperts grouping."""
    # In all three files, splitting 'condition' on '_' recovers pert1/pert2
    # after dropping the 'ctrl' placeholders. Exclude only the query targets.
    gene_index = {g: i for i, g in enumerate(genes)}
    n = len(labels)
    if n < 2:
        raise ValueError("PDS requires at least two test conditions")
    for i, label in enumerate(labels):
        mask = np.ones(len(genes), dtype=bool)
        for g in label.split("_"):
            if g != "ctrl" and g in gene_index:
                mask[gene_index[g]] = False
        if not mask.any():
            raise ValueError("No genes available for PDS")
        cols = np.flatnonzero(mask)
        diff = np.take(true, cols, axis=1)
        np.subtract(pred[i, mask], diff, out=diff)
        np.abs(diff, out=diff)
        order = np.argsort(diff.sum(axis=1))
        rank = int(np.flatnonzero(order == i)[0])
        yield rank + 1, 1.0 - rank / (n - 1)


def _pearson(x, y):
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    r = float(pearsonr(x, y).statistic)
    return r if np.isfinite(r) else None


def _des(real, pred, control, sig):
    if len(sig) < 5:
        return None
    eps = 1e-10
    denom = control[sig] + eps
    x = np.log2((real[sig] + eps) / denom)
    y = np.log2((pred[sig] + eps) / denom)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 5 or np.ptp(x[keep]) == 0 or np.ptp(y[keep]) == 0:
        return None
    rho = float(spearmanr(x[keep], y[keep]).statistic)
    return rho if np.isfinite(rho) else None


def _score(real, pred, control, sig, pds):
    x, y = real - control, pred - control
    top = np.argsort(np.abs(x))[-20:]
    # The authors' implementation counts zero as a non-increase.
    correct = (x > 0) == (y > 0)
    residual = real - pred
    return {
        "rho_delta": _pearson(x, y),
        "rho_delta_de": _pearson(x[top], y[top]),
        "acc_delta": float(correct.mean()),
        "acc_delta_de": float(correct[top].mean()),
        "des": _des(real, pred, control, sig),
        "pds": pds,
        "l2": float(np.linalg.norm(residual)),
        "mse": float(np.mean(residual**2)),
        "mae": float(np.abs(residual).mean()),
    }


def _save(dest, rows):
    by_group = {}
    result = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        result[group] = {}
        counts = {}
        for key in METRICS:
            values = [r[key] for r in subset if r[key] is not None]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {key} for {group}")
            # Conditions with fewer than five DE genes have no DES. Never
            # substitute zero for a whole group with no eligible conditions.
            result[group][key] = float(np.mean(values)) if values else None
            counts[key] = len(values)
        by_group[group] = {
            "total": len(subset),
            "valid": counts["des"],
            "valid_by_metric": counts,
        }
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "agg_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", *METRICS])
        writer.writeheader()
        for group, metrics in result.items():
            writer.writerow({"group": group, **metrics})
    coverage = {
        "metric": "des",
        "total": len(rows),
        "valid": sum(c["valid"] for c in by_group.values()),
        "by_group": by_group,
    }
    (dest / "coverage.json").write_text(json.dumps(coverage, indent=2))
    return result


def evaluate(pop, predictions, dest, round_id):
    """Score one draw, then macro-average within each registered test group."""
    data, draw = pop.data, pop.inputs[round_id]
    genes = list(data.genes)
    if (
        not data.test
        or set(data.groups) != set(data.test)
        or set(draw) != set(data.test)
        or len(genes) != data.x.shape[1]
        or len(genes) < 20
        or len(set(genes)) != len(genes)
    ):
        raise ValueError("Mismatched scBIG conditions, groups or genes")
    # Legacy arrays follow draw order. Pooled matrices have one row per
    # observed cell and can have different lengths across conditions.
    if predictions is None:
        candidates = None
    elif isinstance(predictions, dict):
        candidates = predictions
        if candidates.keys() != data.test.keys() or any(
            not isinstance(x, np.ndarray) or x.shape != (len(data.test[k]), len(genes))
            for k, x in candidates.items()
        ):
            raise ValueError("Invalid scBIG matched counts or conditions")
    else:
        if not isinstance(predictions, np.ndarray) or predictions.shape != (
            len(draw),
            pop.cells,
            len(genes),
        ):
            raise ValueError("Invalid scBIG generated expression")
        candidates = dict(zip(draw, predictions, strict=True))
    if candidates is not None and any(
        not np.isfinite(x).all() or np.any(x < 0) for x in candidates.values()
    ):
        raise ValueError("Invalid scBIG generated expression")
    # The reference uses obs.condition.unique() for the tie-breaking order.
    labels = tuple(sorted(data.test, key=lambda k: int(np.min(data.test[k]))))
    control, true, significant = _reference(pop, labels)
    pred = np.stack(
        [
            (data.x[draw[k]] if candidates is None else candidates[k]).mean(axis=0)
            for k in labels
        ]
    )
    rows = []
    for i, (rank, pds) in enumerate(_pds(labels, genes, pred, true)):
        k = labels[i]
        rows.append(
            {
                "condition": k,
                "group": data.groups[k],
                "n_candidate": len(draw[k])
                if candidates is None
                else len(candidates[k]),
                "n_real": len(data.test[k]),
                "n_de": len(significant[i]),
                "pds_rank": rank,
                **_score(true[i], pred[i], control, significant[i], pds),
            }
        )
    return _save(Path(dest), rows)
