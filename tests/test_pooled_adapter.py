import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import cellflow, pooled_adapter


def test_pooled_counts_and_unchanged_measured_draw(tmp_path):
    labels = sorted(cellflow.GROUPS)
    x = np.arange(80, dtype=np.float32).reshape(8, 10)
    test = {k: np.arange(2 * i, 2 * i + 2) for i, k in enumerate(labels)}
    data = SimpleNamespace(x=x, test=test, pca=np.eye(10), groups={k: k for k in labels})
    pop = SimpleNamespace(
        cells=128, data=data, inputs=[{k: v[:1] for k, v in test.items()}]
    )
    cfg = {"evaluation": {"target_cells": 500}}
    sampled = pooled_adapter.evaluate(pop, None, tmp_path, cfg, 0)
    assert sampled["e_D0"] > 0
    with (tmp_path / "results.csv").open() as f:
        assert {row["candidate_cells"] for row in csv.DictReader(f)} == {"1"}

    pred = {k: np.tile(x[test[k]], (250, 1)) for k in reversed(labels)}
    scores = pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)
    assert all(scores[f"r2_{g}"] == 1 for g in labels)
    with (tmp_path / "results.csv").open() as f:
        assert {row["candidate_cells"] for row in csv.DictReader(f)} == {"500"}
    pred["D1"] = pred["D1"][:-1]
    with pytest.raises(ValueError):
        pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)


def test_pool_before_median(tmp_path):
    inputs = {}
    for split, values in enumerate(([1, 2, 3], [100]), 1):
        path = tmp_path / str(split)
        path.mkdir()
        with (path / "results.csv").open("w") as f:
            f.write("condition,group,r2,e\n")
            for g in cellflow.GROUPS:
                for v in values:
                    f.write(f"{g}_{v},{g},0,{v}\n")
        inputs[split] = ({}, path)
    assert pooled_adapter.summarize(inputs)["e_D0"] == 2.5
