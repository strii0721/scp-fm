import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import pooled_adapter, scbig

CFG = {"evaluation": {"target_cells": "observed"}}


def test_scoring_by_label_and_size(tmp_path):
    data = SimpleNamespace(
        x=np.random.default_rng(6).random((220, 25), dtype=np.float32),
        control=np.arange(50),
        genes=[f"g{i}" for i in range(25)],
        test={"c_d": np.arange(54, 220), "a_ctrl": np.arange(50, 54)},
        groups={"a_ctrl": "single", "c_d": "double"},
    )
    draw = {k: rows[:128] for k, rows in data.test.items()}
    pop = SimpleNamespace(data=data, inputs=[draw], cells=128)
    pred = {k: data.x[data.test[k]] for k in reversed(draw)}
    scores = pooled_adapter.evaluate(pop, pred, tmp_path, CFG, 0)
    assert all(row["mse"] == 0 for row in scores.values())
    with (tmp_path / "results.csv").open() as f:
        assert [r["n_candidate"] for r in csv.DictReader(f)] == ["4", "166"]
    ref = pooled_adapter.evaluate(pop, None, tmp_path / "ref", CFG, 0)
    assert ref["double"]["mse"] > 0
    for bad in ({"c_d": pred["c_d"]}, dict(pred, c_d=pred["c_d"][:128])):
        with pytest.raises(ValueError):
            pooled_adapter.evaluate(pop, bad, tmp_path, CFG, 0)


def test_holdout_groups_not_averaged(tmp_path):
    row = dict.fromkeys(scbig.METRICS, 0.0)
    scores = {
        1: ({"additive": row}, tmp_path),
        2: ({"single": row, "double": dict(row, mae=0.5)}, tmp_path),
        3: ({"rpe1": row}, tmp_path),
    }
    merged = pooled_adapter.summarize(scores)
    assert merged["single"]["mae"] == 0.0
    assert merged["double"]["mae"] == 0.5
    del scores[2][0]["single"]
    with pytest.raises(ValueError):
        pooled_adapter.summarize(scores)
