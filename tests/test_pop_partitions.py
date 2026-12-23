"""Train and test membership across cell lines and complete held-out conditions."""

from pathlib import Path

import numpy as np

from src.data import pop_partitions as partitions
from src.preprocess.pop_splits import TRAIN, partition
from src.utils.config import load_config

CFG = load_config(Path(__file__).parents[1] / "configs/preprocess/pop_fm_dataset.yaml")
SPEC = CFG["preprocess"]


def test_thresholds_and_target_holdout_across_lines():
    mapping = dict(zip("ABCDE", range(5)))
    for line, sizes in enumerate(
        ([127, 128, 511, 512, 513], [512, 511, 512, 128, 127])
    ):
        labels = np.repeat(list(mapping), sizes)
        train, test = partitions.masks(
            labels, np.zeros(len(labels)), mapping, SPEC, line
        )
        assert not (train & test).any()
        for name, fold in mapping.items():
            rows = labels == name
            assert not train[fold, rows].any()
            np.testing.assert_array_equal(
                train[:, rows].sum(0), 4 if sizes[fold] >= 128 else 0
            )
            np.testing.assert_array_equal(test[:, rows].sum(0), int(sizes[fold] >= 512))
            assert test[fold, rows].all() == (sizes[fold] >= 512)


def test_historical_training_controls_only():
    # The preceding eligible target consumes part of the historical random stream.
    control = SPEC["control_label"]
    labels = np.repeat(["A", control], [514, 1000])
    batches = np.arange(len(labels)) % 5
    old = partition(labels, batches, {"A": 1}, SPEC, 2)
    train, test = partitions.masks(labels, batches, {"A": 1}, SPEC, 2)
    rows = labels == control
    assert not test[:, rows].any()
    assert train[0, rows].sum() == 300
    np.testing.assert_array_equal(train[:, rows], old[:, rows] == TRAIN)


def test_draws_preserve_original_row_ids_and_condition_order():
    labels = np.tile(["B", "A", "excluded"], 512)
    groups = partitions.grouped_rows(labels, labels != "excluded")
    assert list(groups) == ["A", "B"]
    for name, rows in groups.items():
        np.testing.assert_array_equal(rows, np.flatnonzero(labels == name))
    pairs = partitions.test_draws(
        {"B": groups["B"], "A": groups["A"]}, CFG, fold=1, line=2
    )
    assert pairs.shape == (2, 2, 100, 128)
    for name, draws in zip(groups, pairs, strict=True):
        assert (labels[draws] == name).all()
        for side in draws:
            np.testing.assert_array_equal(np.unique(side), groups[name])
