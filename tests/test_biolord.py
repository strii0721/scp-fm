"""Synthetic Norman conditions with distinct marker sets and population sizes."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.biolord import METRICS, evaluate


@pytest.fixture
def pop():
    data = SimpleNamespace(
        x=np.zeros((10, 4), dtype=np.float32),
        test={"d": [6, 7, 8, 9], "c": [5], "b": [2, 3, 4], "a": [0, 1]},
        groups={"a": "D0", "b": "D0", "c": "D1", "d": "D2"},
        eval_genes=np.array([[0, 1], [1, 2], [2, 3], [0, 3]]),
    )
    draw = {"a": [0, 1], "b": [2, 3], "c": [5], "d": [6, 7]}
    return SimpleNamespace(data=data, cells=2, inputs=[draw])


def test_biolord_score_uses_per_condition_genes_and_group_denominators(pop, tmp_path):
    y = np.array(
        [
            [[0, 0, 99, 99], [2, 2, 99, 99]],
            [[99, 3, 3, 99], [99, 3, 3, 99]],
            [[99, 99, 1, 3], [99, 99, 1, 3]],
            [[4, 99, 99, 4], [4, 99, 99, 4]],
        ]
    )
    scores = evaluate(pop, y, tmp_path, {"D1": 4, "D0": 2, "D2": 8}, 0)
    assert tuple(scores) == METRICS
    assert scores == {
        "relative_mse_de_D0": 2.5,  # (1 + 9) / 2 conditions / 2
        "relative_mse_de_D1": 1.25,
        "relative_mse_de_D2": 2,
    }
    with (tmp_path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["reference_cells"]) for r in rows] == [2, 3, 1, 4]
    assert [float(r["mse_de"]) for r in rows] == [1, 9, 5, 16]
    with (tmp_path / "agg_results.csv").open() as f:
        aggregate = list(csv.DictReader(f))
    assert [int(r["conditions"]) for r in aggregate] == [2, 1, 1]
    assert [float(r["relative_mse_de"]) for r in aggregate] == [2.5, 1.25, 2]
    assert json.loads((tmp_path / "coverage.json").read_text()) == {
        "valid": 4,
        "total": 4,
    }


def test_biolord_sampled_population_uses_all_available_reference_cells(pop, tmp_path):
    pop.data.x[4, [1, 2]] = 6
    pop.data.x[5] = 12
    pop.data.x[8:, [0, 3]] = 2
    scores = evaluate(pop, None, tmp_path, {"D0": 1, "D1": 2, "D2": 4}, 0)
    assert list(scores.values()) == [2, 0, 0.25]
    with (tmp_path / "results.csv").open() as f:
        assert [int(r["candidate_cells"]) for r in csv.DictReader(f)] == [2, 2, 1, 2]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_biolord_rejects_invalid_reference(pop, tmp_path, bad):
    with pytest.raises(ValueError, match="no-perturbation"):
        evaluate(pop, None, tmp_path, {"D0": 1, "D1": bad, "D2": 1}, 0)


def test_biolord_rejects_inconsistent_groups_or_predictions(pop, tmp_path):
    references = dict.fromkeys(["D0", "D1", "D2"], 1.0)
    with pytest.raises(ValueError, match="predictions"):
        evaluate(pop, np.zeros((4, 1, 4)), tmp_path, references, 0)
    with pytest.raises(ValueError, match="predictions"):
        evaluate(pop, np.full((4, 2, 4), np.nan), tmp_path, references, 0)
    pop.data.groups["d"] = "S"
    with pytest.raises(ValueError, match="subgroups"):
        evaluate(pop, None, tmp_path, references, 0)
