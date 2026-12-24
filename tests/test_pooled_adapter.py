import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import pooled_adapter
from src.evaluation.biolord import METRICS


def test_group_sizes_and_unchanged_single_draw(tmp_path):
    x = np.arange(12, dtype=np.float32).reshape(6, 2)
    test = {"a": np.array([0]), "b": np.arange(1, 3), "c": np.arange(3, 6)}
    data = SimpleNamespace(
        x=x,
        test=test,
        eval_genes=np.array([[0, 1]] * 3),
        groups={"a": "D0", "b": "D1", "c": "D2"},
    )
    pop = SimpleNamespace(
        split=2, cells=128, data=data, inputs=[{k: v[:1] for k, v in test.items()}]
    )
    cfg = {
        "evaluation": {
            "target_cells": "observed",
            "no_perturb_mse": {2: {"D0": 1.0, "D1": 2.0, "D2": 3.0}},
        }
    }
    sampled = pooled_adapter.evaluate(pop, None, tmp_path, cfg, 0)
    assert max(sampled.values()) > 0
    with (tmp_path / "results.csv").open() as f:
        assert {row["candidate_cells"] for row in csv.DictReader(f)} == {"1"}
    pred = {k: x[test[k]] for k in reversed(test)}
    actual = pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)
    assert actual == dict.fromkeys(METRICS, 0.0)
    with (tmp_path / "results.csv").open() as f:
        assert [int(r["candidate_cells"]) for r in csv.DictReader(f)] == [1, 2, 3]
    pred["b"] = pred["b"][:1]
    with pytest.raises(ValueError):
        pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)


def test_equal_split_weights():
    results = {n: (dict.fromkeys(METRICS, n), None) for n in (1, 2)}
    assert pooled_adapter.summarize(results) == dict.fromkeys(METRICS, 1.5)
    with pytest.raises(ValueError):
        pooled_adapter.summarize({1: ({}, None)})
