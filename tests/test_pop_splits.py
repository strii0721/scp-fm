"""Disjointness, target grouping and train-only preprocessing checks."""

from collections import Counter

import numpy as np

from src.preprocess.pop_fm.pop_fm_preprocess import train_statistics
from src.preprocess.pop_fm.pop_splits import (
    UNUSED,
    assign_folds,
    audit,
    partition,
    sizes,
    stratify,
)
from src.preprocess.transforms import cp10k_log1p

SPEC = {
    "folds": 5,
    "split_seed": 10,
    "control_label": "ctrl",
    "train_min_cells": 128,
    "target_min_cells": 512,
    "split_ratios": [0.3, 0.1, 0.3, 0.3],
    "pca_iterations": 3,
    "pca_oversamples": 4,
}


def test_exact_stratified_counts():
    rng = np.random.default_rng(2)
    for n in [1, 2, 3, 8, 10, 11, 73, 128, 700, 701, 2459]:
        groups = rng.integers(0, 56, n)
        totals = sizes(n, SPEC["split_ratios"])
        assert totals[0] >= 1 and totals.sum() == n
        split = stratify(groups, totals, rng)
        np.testing.assert_array_equal(np.bincount(split, minlength=4), totals)


def test_five_fold_control_and_small_condition():
    names = ["ctrl", "tiny", "border", "mid", "rare"] + list("ABCDE")
    symbols = np.repeat(names, [1600, 127, 128, 511, 512] + [513] * 5)
    other = np.repeat(names, [1600, 512, 127, 128, 511] + [512] * 5)
    mapping, tally = assign_folds([Counter(symbols), Counter(other)], SPEC)
    assert np.all(tally >= 1)
    for i, labels in enumerate((symbols, other)):
        batches = np.arange(len(labels)) % 44
        splits = partition(labels, batches, mapping, SPEC, i)
        reports = audit(labels, splits, mapping, SPEC, 128)
        assert splits.shape == (5, len(labels))
        assert np.all(splits[:, labels == "ctrl"] == splits[0, labels == "ctrl"])
        assert all("ctrl" not in row["candidates"] for row in reports)
        assert sum(len(row["candidates"]) for row in reports) == 6
        counts = np.bincount(splits[0, labels == "ctrl"], minlength=UNUSED + 1)
        np.testing.assert_array_equal(counts, [480, 160, 0, 0, 960])
        np.testing.assert_array_equal(splits, partition(labels, batches, mapping, SPEC, i))
        for t in names[1:]:
            group = splits[:, labels == t]
            fold = mapping[t]
            n = group.shape[1]
            assert np.count_nonzero(group == 0) == (3 * n if n >= 128 else 0)
            assert np.all(group[(fold - 1) % 5] == (1 if n >= 512 else 4))
            if n >= 512:
                assert np.sum(group[fold] == 2) == n // 2 and np.sum(group[fold] == 3) == n - n // 2
            else:
                assert np.all(group[fold] == 4)
            if n < 128:
                assert np.all(group == 4)


def test_train_only_statistics_and_normalization(tmp_path):
    raw = np.array([[1, 3, 6], [0, 0, 0]])
    np.testing.assert_allclose(cp10k_log1p(raw)[:, 0], [np.log1p(1000.0), 0])
    x = np.random.default_rng(11).normal(size=(50, 10)).astype("f")
    path = tmp_path / "stats.npz"
    settings = {"genes": 4, "components": 3, "directions": 6}
    baseline = None
    for _ in range(2):
        x[40:] += 50
        train_statistics(x, np.arange(40), SPEC, settings, 3, path)
        with np.load(path) as f:
            np.testing.assert_allclose(f["mean"], x[:40].mean(0), atol=1e-6)
            np.testing.assert_array_equal(f["selected"], np.argsort(-x[:40].var(0))[:4])
            np.testing.assert_allclose(np.linalg.norm(f["directions"], axis=0), 1)
            if baseline is not None:
                np.testing.assert_allclose(baseline, f["components"])
            baseline = f["components"].copy()
