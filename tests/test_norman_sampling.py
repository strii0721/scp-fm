"""Checks on synthetic Norman pools. No archive or training is required."""

import numpy as np
import pytest

from src.data.benchmarks.norman import NormanSplit
from src.data.sampling.norman_sampling import NormanPopulations


@pytest.fixture
def cfg():
    return {
        "cells": 128,
        "preprocess": {"validation_fraction": 0.1, "split_seed": 6427},
        "evaluation": {"rounds": 10, "seed": 12121},
    }


@pytest.fixture
def data():
    rows = np.arange(93 * 180).reshape(93, 180)
    train = {f"A+B{i}": rows[i] for i in range(88)}
    train.update({"control": rows[88], "A+control": rows[89]})
    test = {"Z+A": rows[90], "X+A": rows[91, :29], "Y+A": rows[92]}
    return NormanSplit(
        np.zeros((rows.size, 1), np.float32), train, test, np.array([0]), "toy"
    )


def test_every_validation_condition_occurs_once_per_batch(cfg, data):
    pop = NormanPopulations(data, cfg, 1)
    assert len(pop.valid) == 8
    data.train[pop.valid[0]] = data.train[pop.valid[0]][:17]
    pop = NormanPopulations(data, cfg, 1)
    rows = pop.plan("valid", 12, 8, 12123)
    assert rows.shape == (12, 8, 128)
    np.testing.assert_array_equal(rows, pop.plan("valid", 12, 8, 12123))
    for i, name in enumerate(pop.valid):
        pool = data.train[name]
        draws = rows[:, i, : min(128, len(pool))]
        assert (rows[:, i, len(pool) :] == -1).all()
        assert np.isin(draws, pool).all()
        assert (np.diff(np.sort(draws), axis=1) > 0).all()
        if len(pool) <= 128:
            np.testing.assert_array_equal(draws, np.tile(pool, (12, 1)))
        else:
            assert len(np.unique(np.sort(draws), axis=0)) == 12


@pytest.mark.parametrize("batch", [7, 9])
def test_validation_rejects_missing_or_extra_groups(cfg, data, batch):
    pop = NormanPopulations(data, cfg, 0)
    with pytest.raises(ValueError, match="one group per validation condition"):
        pop.plan("valid", 12, batch, 12123)


def test_training_keeps_original_random_draws(cfg, data):
    pop = NormanPopulations(data, cfg, 3)
    seed = [17, 1, 31]
    rng = np.random.default_rng(seed)
    plan = pop.plan("fit", 3, 8, seed)
    for group in plan.reshape(-1, cfg["cells"]):
        pool = data.train[pop.fit[rng.integers(len(pop.fit))]]
        np.testing.assert_array_equal(
            group, rng.choice(pool, cfg["cells"], replace=False)
        )


def test_rounds_reuse_inputs_across_models_only(cfg, data):
    draws = NormanPopulations(data, cfg, 2).inputs
    assert len(draws) == 10
    assert all(list(r) == sorted(data.test) for r in draws)
    longer = {**cfg, "evaluation": {**cfg["evaluation"], "rounds": 11}}
    repeated = NormanPopulations(data, longer, 2).inputs
    for label, pool in data.test.items():
        rows = np.stack([r[label] for r in draws])
        np.testing.assert_array_equal(rows, np.stack([r[label] for r in repeated[:10]]))
        assert rows.shape == (10, min(128, len(pool)))
        assert np.isin(rows, pool).all()
        assert (np.diff(np.sort(rows), axis=1) > 0).all()
        if len(pool) <= 128:
            np.testing.assert_array_equal(rows, np.tile(pool, (10, 1)))
        else:
            assert len(np.unique(np.sort(rows), axis=0)) == 10
    other = NormanPopulations(data, cfg, 3).inputs
    assert not np.array_equal(draws[0]["Z+A"], other[0]["Z+A"])


@pytest.mark.parametrize("rounds", [0, -1, True, 1.5])
def test_rejects_invalid_rounds(cfg, data, rounds):
    cfg["evaluation"]["rounds"] = rounds
    with pytest.raises(ValueError, match="evaluation rounds"):
        NormanPopulations(data, cfg, 0)
