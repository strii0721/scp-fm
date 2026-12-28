"""Common summaries for Pop-FM. The independent resampling unit is a target gene."""

from collections import defaultdict

import numpy as np


def group_average(rows, keys, fields):
    """Report one equally weighted mean per field, keeping all-missing groups as None."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[key] for key in keys)].append(row)
    results = []
    for group, members in sorted(buckets.items()):
        record = dict(zip(keys, group))
        for field in fields:
            x = np.asarray([member[field] for member in members], dtype=float)
            valid = x[np.isfinite(x)]
            record[field] = float(valid.mean()) if valid.size else None
        results.append(record)
    return results


def target_bootstrap(rows, field, lines, repetitions, seed):
    """Bootstrap one value per (target, line), after averaging repeats and seeds.

    The same target may occur in multiple cell lines. Resampling a row of the
    matrix keeps those measurements together. Each cell line has equal weight.
    """
    rows = list(rows)
    lines = sorted(lines)
    targets = sorted({r["condition"] for r in rows})
    if repetitions < 1 or not targets or not lines or len(set(lines)) != len(lines):
        raise ValueError("Expected perturbation scores, distinct lines and positive repetitions")
    line_index = {line: i for i, line in enumerate(lines)}
    target_index = {target: i for i, target in enumerate(targets)}
    x = np.full((len(targets), len(lines)), np.nan)
    for row in rows:
        if row["line"] not in line_index or row[field] is None or not np.isfinite(row[field]):
            raise ValueError(f"Unexpected line or invalid {field} value")
        i, j = target_index[row["condition"]], line_index[row["line"]]
        if np.isfinite(x[i, j]):
            raise ValueError(f"Duplicate target and cell line: {row['condition']}, {row['line']}")
        x[i, j] = row[field]
    if not np.isfinite(x).any(axis=0).all():
        raise ValueError(f"Missing cell line for {field}")

    rng = np.random.default_rng(seed)
    values = np.empty(repetitions)
    accepted = rejected = 0
    while accepted < repetitions:
        sample = x[rng.integers(len(x), size=len(x))]
        if not np.isfinite(sample).any(axis=0).all():
            rejected += 1
            continue
        values[accepted] = np.nanmean(sample, axis=0).mean()
        accepted += 1
    return {
        "n_targets": len(targets),
        "n_conditions": len(rows),
        "lines": lines,
        "estimate": float(np.nanmean(x, axis=0).mean()),
        "ci": np.quantile(values, [0.025, 0.975]).tolist(),
        "repetitions": repetitions,
        "resampled_empty_lines": rejected,
        "bootstrap": values,
    }
