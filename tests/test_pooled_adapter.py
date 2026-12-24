import csv
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from src.evaluation import pooled_adapter, poppert

CFG = {"evaluation": {"target_cells": 512}}


def test_large_generated_populations_and_original_sample(tmp_path, monkeypatch):
    rng = np.random.default_rng(77)
    test = {"a": np.arange(30), "b": np.arange(30, 197)}
    data = SimpleNamespace(
        x=rng.random((222, 18), dtype=np.float32),
        control=np.arange(197, 222),
        genes=[f"g{i}" for i in range(18)],
        test=test,
        groups=dict.fromkeys(test, "replogle"),
    )
    draw = {k: rows[:128] for k, rows in test.items()}
    pop = SimpleNamespace(data=data, inputs=[draw], cells=128, evaluation_threads=1)
    pred = {k: rng.random((512, 18), dtype=np.float32) for k in reversed(draw)}

    def fake_cell_scores(pop, groups, real, control, threads):
        keys = [k for k in poppert.METRICS if k not in {"emd", "energy_distance"}]
        return {k: dict.fromkeys(keys, 1.0) for k in groups}

    monkeypatch.setattr(poppert, "cell_scores", fake_cell_scores)
    pooled_adapter.evaluate(pop, pred, tmp_path, CFG, 0)
    with (tmp_path / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        k = row["condition"]
        assert int(row["n_candidate"]) == 512
        assert int(row["n_real"]) == len(test[k])
        emd = np.mean(
            [
                wasserstein_distance(x, y)
                for x, y in zip(pred[k].T, data.x[test[k]].T, strict=True)
            ]
        )
        assert float(row["emd"]) == pytest.approx(emd)
    pooled_adapter.evaluate(pop, None, tmp_path / "ref", CFG, 0)
    with (tmp_path / "ref" / "results.csv").open() as handle:
        assert [int(r["n_candidate"]) for r in csv.DictReader(handle)] == [30, 128]
    for bad in ({"b": pred["b"]}, dict(pred, a=pred["a"][:128])):
        with pytest.raises(ValueError):
            pooled_adapter.evaluate(pop, bad, tmp_path, CFG, 0)


def test_distinct_datasets(tmp_path):
    datasets = ("norman", "adamson", "replogle")
    results = {
        split: ({name: dict.fromkeys(poppert.METRICS, split / 10)}, tmp_path)
        for split, name in enumerate(datasets, 1)
    }
    merged = pooled_adapter.summarize(results)
    assert [merged[g]["emd"] for g in datasets] == [0.1, 0.2, 0.3]
    results[1] = results[2]
    with pytest.raises(ValueError):
        pooled_adapter.summarize(results)
