"""Disjointness, target grouping and train-only preprocessing checks."""

from collections import Counter

import numpy as np

from src.preprocess.pop_fm_preprocess import train_statistics
from src.preprocess.pop_splits import assign_folds, audit, partition, sizes, stratify
from src.preprocess.transforms import cp10k_log1p

SPEC = {
    "folds": 5,
    "split_seed": 10,
    "control_label": "ctrl",
    "target_min_cells": 700,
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
    symbols = np.repeat(["ctrl", "rare"] + list("ABCDE"), [800, 1] + [700] * 5)
    other = np.repeat(["ctrl", "rare"] + list("ABCDE"), [800, 701] + [700] * 5)
    mapping, tally = assign_folds([Counter(symbols), Counter(other)], SPEC)
    assert np.all(tally >= 1)
    for index, labels in enumerate((symbols, other)):
        batches = np.arange(len(labels)) % 44
        splits = partition(labels, batches, mapping, SPEC, index)
        reports = audit(labels, splits, mapping, SPEC, 128)
        assert reports[0]["validation_replacement"] == len(set(labels)) - int(not index)
        result = splits[:, labels == "rare"]
        assert np.all(result[mapping["rare"] + 1] >= 2)
        assert np.all(splits[1:, labels == "ctrl"] == splits[0, labels == "ctrl"])
        assert sum(len(row["candidates"]) - 1 for row in reports[1:]) == 5 + index
        np.testing.assert_array_equal(splits, partition(labels, batches, mapping, SPEC, index))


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
