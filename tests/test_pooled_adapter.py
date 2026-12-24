import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import perturbnet, pooled_adapter


def test_reference_counts_and_unchanged_measured_draw(tmp_path):
    x = np.random.default_rng(42).random((6, 55))
    test = {"a": np.arange(2), "b": np.arange(2, 6)}
    data = SimpleNamespace(
        x=x, test=test, eval_genes=np.array([np.arange(50)] * 2), table4={"a"}
    )
    pop = SimpleNamespace(
        cells=128, data=data, inputs=[{k: rows[:1] for k, rows in test.items()}]
    )
    cfg = {"evaluation": {"target_cells": "observed"}}
    sampled = pooled_adapter.evaluate(pop, None, tmp_path, cfg, 0)
    assert sampled["mean_r2_all"] < 1
    with (tmp_path / "results.csv").open() as f:
        assert {row["candidate_cells"] for row in csv.DictReader(f)} == {"1"}
    pred = {k: x[test[k]] for k in reversed(test)}
    scores = pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)
    assert scores == dict.fromkeys(perturbnet.METRICS, 1.0)
    with (tmp_path / "results.csv").open() as f:
        assert [int(r["candidate_cells"]) for r in csv.DictReader(f)] == [2, 4]
    pred["a"] = pred["a"][:1]
    with pytest.raises(ValueError):
        pooled_adapter.evaluate(pop, pred, tmp_path, cfg, 0)


def test_table4_condition_filter_before_summary(tmp_path):
    results = {}
    for split, values in enumerate(([0.2, 0.4], [0.9]), 1):
        path = tmp_path / str(split)
        path.mkdir()
        with (path / "results.csv").open("w") as f:
            f.write("condition,in_table4,r2_all,r2_50\n")
            for i, v in enumerate(values):
                f.write(f"{i},1,{v},{v}\n")
            f.write("other,0,-2,-1\n")
        results[split] = ({}, path)
    scores = pooled_adapter.summarize(results)
    assert scores["median_r2_50"] == pytest.approx(0.4)
    assert scores["mean_r2_all"] == pytest.approx(0.5)
