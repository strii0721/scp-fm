"""Fixed Pop-FM target groups, internal validation, and shared test rows."""

import random
from pathlib import Path

import numpy as np

from src.data.pop_fm import pop_partitions as partitions
from src.preprocess.pop_fm.pop_splits import TRAIN, VAL, partition
from src.utils.config import load_config

CFG = load_config(Path(__file__).parents[1] / "configs/preprocess/pop_fm_dataset.yaml")
SPEC = CFG["preprocess"]
CONTROL = SPEC["control_label"]


def test_target_groups_use_registered_shuffle_after_global_holdout():
    train = [f"gene_{i:04d}" for i in range(1290)]
    test = [f"target_{i:02d}" for i in range(55)]
    # Counts from separate lines must never be summed to reach a threshold.
    first = {
        **dict.fromkeys(reversed(train), 511),
        **dict.fromkeys(test, 128),
        CONTROL: 900,
    }
    second = {**dict.fromkeys(train, 128), **dict.fromkeys(test, 512), "tiny": 127}
    first["tiny"] = 127
    random.Random(6427).shuffle(train)
    expected = {"fit": train[129:], "validation": train[:129], "test": test}
    assert partitions.target_groups([first, second], SPEC) == expected
    assert partitions.target_groups([second, first], SPEC) == expected


def test_thresholds_per_line_and_no_reassignment_of_held_out_targets():
    groups = {"fit": ["A"], "validation": ["B"], "test": ["C", "D"]}
    for line, sizes in enumerate(([127, 128, 511, 512], [511, 127, 512, 128])):
        labels = np.repeat(["A", "B", "C", "D", CONTROL], [*sizes, 1000])
        batches = np.arange(len(labels)) % 5
        fit, val, test = partitions.masks(labels, batches, groups, SPEC, line)
        assert not ((fit & val) | (fit & test) | (val & test)).any()
        for name, n in zip("ABCD", sizes, strict=True):
            rows = labels == name
            np.testing.assert_array_equal(fit[rows], name == "A" and n >= 128)
            np.testing.assert_array_equal(val[rows], name == "B" and n >= 128)
            np.testing.assert_array_equal(test[rows], n >= 512)


def test_historical_control_ids_for_fit_and_validation():
    # The preceding eligible target consumes part of the historical random stream.
    labels = np.repeat(["A", CONTROL], [514, 1000])
    batches = np.arange(len(labels)) % 5
    legacy = {**SPEC, "folds": 5, "split_ratios": [0.30, 0.10, 0.30, 0.30]}
    old = partition(labels, batches, {"A": 1}, legacy, 2)[0]
    groups = {"fit": [], "validation": [], "test": ["A"]}
    fit, val, test = partitions.masks(labels, batches, groups, SPEC, 2)
    rows = labels == CONTROL
    assert not test[rows].any()
    assert (fit[rows].sum(), val[rows].sum()) == (300, 100)
    np.testing.assert_array_equal(fit[rows], old[rows] == TRAIN)
    np.testing.assert_array_equal(val[rows], old[rows] == VAL)


def test_draws_preserve_original_row_ids_and_condition_order():
    labels = np.tile(["B", "A", "excluded"], 512)
    groups = partitions.grouped_rows(labels, labels != "excluded")
    assert list(groups) == ["A", "B"]
    for name, rows in groups.items():
        np.testing.assert_array_equal(rows, np.flatnonzero(labels == name))
    pairs = partitions.make_draws({"B": groups["B"], "A": groups["A"]}, CFG, line=2)
    assert pairs.shape == (2, 2, 100, 128)
    for name, draws in zip(groups, pairs, strict=True):
        assert (labels[draws] == name).all()
        for side in draws:
            np.testing.assert_array_equal(np.unique(side), groups[name])
