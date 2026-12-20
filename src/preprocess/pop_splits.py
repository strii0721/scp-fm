"""Deterministic cell-level and target-level partitions for EXP_002."""

from __future__ import annotations

from collections import Counter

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
    """Return a row-indexed [split,cell] array. Non-test small targets never enter a test pool."""
    rng = np.random.default_rng([spec["split_seed"], line])
    k = spec["folds"]
    splits = np.full((k + 1, len(symbols)), UNUSED, dtype=np.uint8)
    order = np.argsort(symbols, kind="stable")
    labels, start, sizes_all = np.unique(symbols[order], return_index=True, return_counts=True)
    for label, pos, count in zip(labels, start, sizes_all):
        idx = order[pos : pos + count]
        subset = stratify(batches[idx], sizes(count, spec["split_ratios"]), rng)
        splits[0, idx] = subset
        if label == spec["control_label"]:
            splits[1:, idx] = subset
            continue
        test_fold = fold_map[label]
        splits[1:, idx] = TRAIN
        splits[1 + (test_fold - 1) % k, idx] = VAL
        if count >= spec["target_min_cells"]:
            half = stratify(batches[idx], [count // 2, count - count // 2], rng)
            splits[1 + test_fold, idx] = POOL + half
        else:
            splits[1 + test_fold, idx] = UNUSED
    return splits


def audit(symbols, splits, fold_map, spec, cells):
    """Fail if any held-out target can leak across cells/lines or a pool is undersized."""
    counts = Counter(symbols)
    order = np.argsort(symbols, kind="stable")
    labels, starts = np.unique(symbols[order], return_index=True)
    reports = []
    k = spec["folds"]
    for i, split in enumerate(splits):
        report = {
            "row_counts": np.bincount(split, minlength=5).tolist(),
            "candidates": {},
            "training_conditions": 0,
            "training_replacement": 0,
            "validation_replacement": 0,
            "validation_conditions": 0,
        }
        for label, pos in zip(labels, starts):
            n = counts[label]
            idx = order[pos : pos + n]
            group = split[idx]
            a, b, c, d, _ = np.bincount(group, minlength=5)
            eligible = n >= spec["target_min_cells"]
            if label == spec["control_label"]:
                assert np.array_equal(group, splits[0, idx])
            elif i:
                fold = fold_map[label]
                if fold == i - 1:
                    assert not a and not b
                    assert (c + d == n) if eligible else np.all(group == UNUSED)
                elif fold == i % k:
                    assert b == n
                else:
                    assert a == n
            if a:
                report["training_conditions"] += 1
                report["training_replacement"] += int(a < cells)
            if b and eligible and (not i or label != spec["control_label"]):
                report["validation_conditions"] += 1
                report["validation_replacement"] += int(b < cells)
            if eligible and (c or d):
                assert min(c, d) >= cells
                report["candidates"][str(label)] = [int(a), int(b), int(c), int(d)]
        reports.append(report)
    return reports
