from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import perturbdiff, pooled_adapter

CFG = {"evaluation": {"target_cells": "observed", "threads": 1}}


def test_per_condition_counts_and_single_reference(tmp_path, monkeypatch):
    data = SimpleNamespace(
        x=np.ones((210, 5)), test={"a": np.arange(30), "b": np.arange(30, 210)}
    )
    pop = SimpleNamespace(data=data, cells=128)
    pred = {k: data.x[rows] for k, rows in data.test.items()}
    monkeypatch.setattr(perturbdiff, "evaluate", lambda pop, x, *args: x)
    assert pooled_adapter.evaluate(pop, None, tmp_path, CFG, 0) is None
    assert pooled_adapter.evaluate(pop, pred, tmp_path, CFG, 0) is pred
    # The legacy evaluator allows fixed size. This protocol must reject it.
    with pytest.raises(ValueError):
        pooled_adapter.evaluate(
            pop, dict.fromkeys(pred, data.x[:128]), tmp_path, CFG, 0
        )
    with pytest.raises(ValueError):
        pooled_adapter.evaluate(pop, {"a": pred["a"]}, tmp_path, CFG, 0)


def test_single_split_preserves_metrics(tmp_path):
    scores = dict.fromkeys(perturbdiff.METRICS, 0.25)
    assert pooled_adapter.summarize({1: (scores, tmp_path)}) == scores
    with pytest.raises(ValueError):
        pooled_adapter.summarize({2: (scores, tmp_path)})
    with pytest.raises(ValueError):
        pooled_adapter.summarize({1: ({"r2": 1}, tmp_path)})
