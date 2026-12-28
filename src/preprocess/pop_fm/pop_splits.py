"""Deterministic cell-level and target-level partitions for Pop-FM."""

from __future__ import annotations

import numpy as np

TRAIN, VAL, POOL, EVAL, UNUSED = range(5)


def sizes(n, ratios):
    """Round jointly with a non-empty training subset, even for tiny conditions."""
    fractional = np.asarray(ratios) * n
    result = np.floor(fractional).astype(int)
    left = int(n - result.sum())
    result[np.argsort(result - fractional, kind="stable")[:left]] += 1
    if result[0] == 0:
        result[result.argmax()] -= 1
        result[0] += 1
    return result


def stratify(batches, counts, rng):
    """Meet exact subset sizes, allocating each subset proportionally to remaining batches."""
    _, strata = np.unique(batches, return_inverse=True)
    order = rng.permutation(len(strata))
    order = order[np.argsort(strata[order], kind="stable")]
    remaining = np.bincount(strata)
    offset = np.r_[0, np.cumsum(remaining)[:-1]]
    result = np.full(len(order), -1, dtype=np.int8)
    assert len(order) == sum(counts)
    for label, count in enumerate(counts):
        if count == 0:
            continue
        quota = remaining * (count / remaining.sum())
        take = np.floor(quota).astype(int)
        # Randomly resolve ties instead of assigning small batches to early subsets.
        ranking = np.lexsort((rng.random(len(remaining)), take - quota))
        take[ranking[: int(count - take.sum())]] += 1
        for i in np.flatnonzero(take):
            result[order[offset[i] : offset[i] + take[i]]] = label
        offset += take
        remaining -= take
    if (result < 0).any() or not np.array_equal(np.bincount(result, minlength=len(counts)), counts):
        raise RuntimeError("Incomplete stratified split")
    return result


def assign_folds(counts, spec):
    """Balance eligible conditions across lines first, then all targets.

    Labels are shared across lines. Missing target IDs are represented by their
    distinct symbols after checking the one-to-one mappings for all known IDs.
    """
    k = spec["folds"]
    rng = np.random.default_rng(spec["split_seed"])
    targets = sorted(set().union(*counts) - {spec["control_label"]})
    eligible = {
        t: np.array([c[t] >= spec["target_min_cells"] for c in counts], dtype=int) for t in targets
    }
    rng.shuffle(targets)
    targets.sort(key=lambda t: -eligible[t].sum())
    by_line = np.zeros((k, len(counts)), dtype=int)
    totals = np.zeros(k, dtype=int)
    mapping = {}
    for target in targets:
        added = eligible[target]
        cost = (by_line * added).sum(1)
        j = int(np.lexsort((rng.random(k), totals, cost))[0])
        mapping[target] = j
        by_line[j] += added
        totals[j] += 1
    return mapping, by_line


def partition(symbols, batches, fold_map, spec, line):
    """Hold out targets by fold. Controls can enter training and validation only."""
    rng = np.random.default_rng([spec["split_seed"], line])
    k = spec["folds"]
    splits = np.full((k, len(symbols)), UNUSED, dtype=np.uint8)
    order = np.argsort(symbols, kind="stable")
    labels, start, sizes_all = np.unique(symbols[order], return_index=True, return_counts=True)
    for label, pos, count in zip(labels, start, sizes_all):
        idx = order[pos : pos + count]
        if label == spec["control_label"]:
            # Preserve the registered IDs and RNG state for subsequent knockdowns.
            blocks = stratify(batches[idx], sizes(count, spec["split_ratios"]), rng)
            splits[:, idx] = np.where(blocks <= VAL, blocks, UNUSED)
            continue
        if count < spec["train_min_cells"]:
            continue
        test = fold_map[label]
        validation = (test - 1) % k
        splits[:, idx] = TRAIN
        splits[test, idx] = splits[validation, idx] = UNUSED
        if count >= spec["target_min_cells"]:
            half = stratify(batches[idx], [count // 2, count - count // 2], rng)
            splits[test, idx] = POOL + half
            splits[validation, idx] = VAL
    return splits


def audit(symbols, splits, fold_map, spec, cells):
    """Check the exact role of every cell, including excluded small perturbations."""
    k = spec["folds"]
    if splits.shape != (k, len(symbols)) or k < 3:
        raise ValueError("Invalid number of folds or cells")
    order = np.argsort(symbols, kind="stable")
    labels, starts, counts = np.unique(symbols[order], return_index=True, return_counts=True)
    reports = []
    for i, split in enumerate(splits):
        report = {
            "row_counts": np.bincount(split, minlength=5).tolist(),
            "candidates": {},
            "training_conditions": 0,
            "validation_conditions": 0,
        }
        for label, pos, n in zip(labels, starts, counts):
            idx = order[pos : pos + n]
            group = split[idx]
            actual = np.bincount(group, minlength=5)
            a, b, c, d, _ = actual
            expected = np.zeros(5, dtype=int)
            if label == spec["control_label"]:
                if not np.array_equal(group, splits[0, idx]):
                    raise ValueError("Control cell IDs differ between folds")
                expected[:2] = sizes(n, spec["split_ratios"])[:2]
                expected[UNUSED] = n - expected[:2].sum()
            else:
                fold = fold_map[label]
                if fold == i and n >= spec["target_min_cells"]:
                    expected[POOL], expected[EVAL] = n // 2, n - n // 2
                elif fold == (i + 1) % k and n >= spec["target_min_cells"]:
                    expected[VAL] = n
                elif fold not in (i, (i + 1) % k) and n >= spec["train_min_cells"]:
                    expected[TRAIN] = n
                else:
                    expected[UNUSED] = n
            if not np.array_equal(actual, expected):
                raise ValueError(f"Fold B{i + 1} {label}: {actual} != {expected}")
            if any(0 < count < cells for count in actual[:4]):
                raise ValueError(f"Undersized group B{i + 1} {label}")
            report["training_conditions"] += int(a > 0)
            report["validation_conditions"] += int(b > 0)
            if c and d:
                report["candidates"][str(label)] = [int(a), int(b), int(c), int(d)]
        reports.append(report)
    return reports
