"""Audit matching Pop-FM scores within a verified series or across two series.

No model selection and no extra hypothesis tests. Average individual draws within
each condition, then use equal line weights, as in the registered reports.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

KEY = ("case", "seed", "line", "condition", "repeat")
HOLDOUT_ERRORS = ("centered_sw2", "variance_mae", "zero_mae", "corr_rmse")
REFERENCE_METRICS = ("sw2", "w2", *HOLDOUT_ERRORS)


def rows(folder, filename):
    with (folder / "summary" / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(folder):
    """Use only knockdowns, including when reading pre-change reports."""
    entries = [r for r in rows(folder, "draws.csv") if r.get("control", "False") == "False"]
    result = {tuple(row[k] for k in KEY): row for row in entries}
    if not entries or len(result) != len(entries):
        raise ValueError(f"Missing or non-unique draws in {folder}")
    return result


def decomposition(full, centered, alternate):
    """The mean shift is computed for each individual draw before averaging."""
    if not full or full.keys() != centered.keys() or full.keys() != alternate.keys():
        raise ValueError("Draw sets differ")
    conditions = defaultdict(list)
    for key, record in full.items():
        for field in ("draw_hash", "noise_hash"):
            if record[field] != centered[key][field] or record[field] != alternate[key][field]:
                raise ValueError(f"Different cells or noise for {key}")
        a = float(record["generated_holdout_sw2"])
        b = float(centered[key]["pop_centered_sw2"])
        c = float(alternate[key]["pop_centered_sw2"])
        if (
            min(a, b, c) < 0
            or not np.isfinite([a, b, c]).all()
            or abs(b - c) > 1e-4
            or a + 1e-5 < b
        ):
            raise ValueError(f"Incompatible distances for {key}")
        mean2 = max(0, a * a - b * b)
        conditions[key[2:4]].append([a, b, np.sqrt(mean2), mean2, b * b, a * a, abs(b - c)])
    by_line = defaultdict(list)
    for (line, _), v in conditions.items():
        by_line[line].append(np.mean(v, axis=0))
    results = {k: np.mean(v, axis=0) for k, v in by_line.items()}
    results["overall"] = np.mean(list(results.values()), axis=0)
    for line, (d, c, m, m2, c2, d2, gap) in results.items():
        yield {
            "line": line,
            "full_sw2": d,
            "centered_sw2": c,
            "projected_mean": m,
            "mean_square": m2,
            "centered_square": c2,
            "full_square": d2,
            "mean_share": m2 / d2 if d2 else None,
            "mean_abs_centered_gap": gap,
        }


def _checked_sw2(archive, group, shape):
    """Verify the complete per-condition scores but only compare SW2 across versions."""
    sw2 = archive[f"{group}_sw2"]
    metrics = REFERENCE_METRICS if f"{group}_w2" in archive.files else ("sw2",)
    if f"{group}_centered_w2" in archive.files:
        metrics = (*metrics, "centered_w2")
        if sw2.shape != (*shape, 1):
            raise ValueError("Expected Y-only reference scores for centered W2")
    if f"{group}_mean_l2" in archive.files:
        metrics = (*metrics, "mean_l2")
    if f"{group}_mmd2" in archive.files:
        metrics = (*metrics, "mmd2")
    # Y is the final column in old paired archives and the only column now.
    width = sw2.shape[-1] if sw2.ndim == 3 else 0
    if width not in (1, 2) or (width == 1 and len(metrics) == 1):
        raise ValueError(f"Inconsistent reference distances for {group}")
    error_width = None
    for metric in metrics:
        key = f"{group}_{metric}"
        x = sw2 if metric == "sw2" else archive[key]
        if metric in HOLDOUT_ERRORS and error_width is None:
            error_width = 1 if x.shape == (*shape, 1) else 2
        columns = error_width if width == 2 and metric in HOLDOUT_ERRORS else width
        if x.shape != (*shape, columns):
            raise ValueError(f"Inconsistent reference distances for {key}")
        if metric == "corr_rmse":
            # Each comparison sample determines eligibility across all replicates.
            missing = np.isnan(x).all(axis=1)
            x = x.transpose(0, 2, 1)[~missing]
        if not np.isfinite(x).all() or (metric != "mmd2" and (x < 0).any()):
            raise ValueError(f"Invalid reference distances for {key}")
    return sw2[:, :, -1]


def reference_check(old, new):
    """Compare C positions and SW2 across archived and current metric sets."""
    count, gap = 0, 0.0
    with np.load(old) as a, np.load(new) as b:
        groups = {key.removesuffix("_positions") for key in a.files if key.endswith("_positions")}
        legacy = {f"{k}_{m}" for k in groups for m in ("positions", "sw2")}
        expanded = {f"{k}_{m}" for k in groups for m in ("positions", *REFERENCE_METRICS)}
        centered = expanded | {f"{k}_centered_w2" for k in groups}
        means = centered | {f"{k}_mean_l2" for k in groups}
        current = means | {f"{k}_mmd2" for k in groups}
        if not groups or any(set(s.files) not in (legacy, expanded, centered, means, current) for s in (a, b)):
            raise ValueError("Different or incomplete reference groups")
        for group in sorted(groups):
            name = f"{group}_positions"
            pos = a[name]
            if (
                pos.ndim != 4
                or not pos.size
                or pos.shape[2] != 2
                or not np.array_equal(pos, b[name])
            ):
                raise ValueError(f"Different reference cells for {name}")
            x, y = (_checked_sw2(s, group, pos.shape[:2]) for s in (a, b))
            gap = max(gap, float(np.abs(x - y).max()))
            count += pos.shape[0] * pos.shape[1]
    return {"job": new.parent.name, "reference_draws": count, "max_abs_sw2_gap": gap}


def score_check(left, right):
    """Repeated Pop-FM scoring may differ slightly on different GPUs."""
    if left.keys() != right.keys() or not left:
        raise ValueError("Different paired scores")
    for key, a in left.items():
        if any(a[k] != right[key][k] for k in ("draw_hash", "noise_hash")):
            raise ValueError(f"Different repeated samples for {key}")
    for metric in HOLDOUT_ERRORS:
        field = "pop_" + metric
        diffs = []
        for key, a in left.items():
            x, y = a[field], right[key][field]
            if metric == "corr_rmse" and x == y == "":
                continue
            diffs.append(abs(float(x) - float(y)))
        if not diffs or not np.isfinite(diffs).all():
            raise ValueError(f"Missing or invalid repeated {metric}")
        yield {
            "metric": metric,
            "draws": len(diffs),
            "nonzero_differences": int(np.count_nonzero(diffs)),
            "mean_abs_gap": float(np.mean(diffs)),
            "max_abs_gap": max(diffs),
        }


def save(directory, name, table):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]))
        out.writeheader()
        out.writerows(table)


def summary_changes(original, current, index):
    """Compare reports with the same evaluation settings and metric names."""

    def difference(metric, x, y):
        return {
            "metric": metric,
            "original": float(x),
            "revised": float(y),
            "revised_minus_original": float(y) - float(x),
        }

    filename = "overall.csv" if index < 2 else "intervals.csv"
    for x, y in zip(rows(original, filename), rows(current, filename), strict=True):
        if index == 0:
            if x["cells"] != y["cells"] or x["chance"] != y["chance"]:
                raise ValueError("Different retrieval setup")
            yield difference(f"recall_at_1_{x['cells']}", x["recall_at_1"], y["recall_at_1"])
        elif index == 1:
            if ("input" in x) != ("input" in y):
                # The historical maximum and its quantile are different endpoints.
                yield difference("holdout", x["holdout"], y["holdout"])
                continue
            for key in ("input", "holdout", "t_model", "tau"):
                if key in x:
                    yield difference(key, x[key], y[key])
        else:
            if x["metric"] != y["metric"]:
                raise ValueError("Different comparison metric")
            for key in ("pop", "baseline", "delta"):
                yield difference(f"{key}_{x['metric']}", x[key], y[key])


def compare(root, first=1, compare_original=False, dest=None):
    """Keep per-experiment tables separate from the original summary files."""
    if __package__:
        from .verify_pop_series import verify
    else:
        from verify_pop_series import verify

    verify(root, first, compare_original)
    tasks = [root / f"exp_{i:03}" for i in range(first, first + 4)]
    full, centered, alternate = map(indexed, tasks[1:])
    components = list(decomposition(full, centered, alternate))
    repeated = list(score_check(centered, alternate))
    tables = [(3, "repeated_scores.csv", repeated)]
    if compare_original:
        original = [root / f"exp_{i:03}" for i in range(1, 5)]
        verify(root)
        before, left, right = map(indexed, original[1:])
        if before.keys() != full.keys() or any(
            before[key][field] != full[key][field]
            for key in before
            for field in ("draw_hash", "noise_hash")
        ):
            raise ValueError("Different cross-series samples or noise")
        previous = list(decomposition(before, left, right))
        components = [
            {"version": version, **row}
            for version, data in enumerate((previous, components), start=1)
            for row in data
        ]
        jobs = sorted({f"{case}_pop_{seed}" for case, seed, *_ in full})
        checks = []
        for job in jobs:
            path = Path("runs") / job / "references.npz"
            checks.append(reference_check(original[1] / path, tasks[1] / path))
        tables.append((1, "reference_checks.csv", checks))
        for i, (old, new) in enumerate(zip(original, tasks, strict=True)):
            tables.append((i, "versions.csv", list(summary_changes(old, new, i))))
    tables.append((1, "sw2_components.csv", components))
    for index, name, values in tables:
        task = tasks[index]
        directory = (dest / task.name if dest else task) / "analysis"
        save(directory, name, values)
        print(f"Saved {directory / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--first", type=int, default=1, help="first of four matching reports")
    parser.add_argument(
        "--compare-original", action="store_true", help="also compare with EXP_001–004"
    )
    parser.add_argument("--dest", type=Path, help="optional separate root for analysis tables")
    args = parser.parse_args()
    compare(args.root, args.first, args.compare_original, args.dest)
