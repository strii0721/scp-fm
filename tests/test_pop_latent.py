"""Direct checks of Recall@1 and block-wise label permutations."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.evaluation.pop_fm.pop_latent import (
    LatentEvaluator,
    distance_matrix,
    evaluate,
    nearest_weights,
)
from src.evaluation.pop_fm.reports.latent_report import permutation_test


def test_nearest_neighbor_ties_and_duplicate_predictions():
    x = torch.tensor([[[0, 0], [1, 0], [0, 0]]])
    y = torch.tensor([[[0, 0], [2, 0], [3, 0]]])
    d = distance_matrix(x, y).numpy()
    np.testing.assert_array_equal(d, [[[0, 4, 9], [1, 1, 4], [0, 4, 9]]])
    np.testing.assert_array_equal(nearest_weights(d)[0].diagonal(), [1, 0.5, 0])
    with pytest.raises(ValueError):
        nearest_weights([[np.inf]])


def test_latent_evaluator_matrix_encodings_and_ties():
    queries = torch.zeros((2, 3, 2, 2), requires_grad=True)
    candidates = torch.zeros_like(queries)
    candidates[0, 0, 0, 1] = 1
    candidates[0, 1, 1, 0] = -1
    candidates[0, 2, 1, 1] = 2
    hits, distances = LatentEvaluator.score(queries, candidates, return_distances=True)
    np.testing.assert_array_equal(distances[0], [[1, 1, 4]] * 3)
    np.testing.assert_array_equal(hits, [[0.5, 0.5, 0], [1 / 3] * 3])
    np.testing.assert_array_equal(LatentEvaluator.score(queries, candidates), hits)
    with pytest.raises(ValueError):
        LatentEvaluator.score(queries, candidates.flatten(2))
    with pytest.raises(ValueError):
        LatentEvaluator.score(queries, candidates.fill_(float("nan")))


def test_permutation_blocks_and_line_weighting():
    blocks = {("B1", "a"): np.eye(2), ("B2", "a"): np.ones((3, 3)) / 3, ("B1", "b"): np.eye(3)}
    test, null = permutation_test(blocks, 9999, 22)
    assert test["observed"] == pytest.approx(((2 + 1) / 5 + 1) / 2)
    # All three candidates in the middle block tie. The other two blocks must
    # match exactly to reach the observed value. The exact null probability is 1/12.
    assert test["p"] == pytest.approx(1 / 12, abs=0.01)
    assert test["p"] == (1 + test["exceedances"]) / 10000
    assert np.mean(null) == pytest.approx((2 / 5 + 1 / 3) / 2, abs=0.01)
    assert permutation_test({("B1", "a"): np.ones((3, 3)) / 3}, 20, 2)[0]["p"] == 1


def test_nested_retrieval_excludes_control(tmp_path):
    class Encoder(torch.nn.Module):
        def forward(self, cells):
            return cells.mean(dim=1)

    x = np.arange(60, dtype=np.float32)[:, None]
    line = SimpleNamespace(
        name="a",
        control="ctrl",
        x=x,
        test={
            t: (np.arange(10) + i * 20, np.arange(10, 20) + i * 20)
            for i, t in enumerate(("a", "ctrl", "z"))
        },
    )
    data = SimpleNamespace(case_index=0, case="B1", lines=[line])
    cfg = {
        "cases": ["B1"],
        "seeds": [17],
        "preprocess": {"control_label": "ctrl"},
        "cells": 8,
        "evaluation": {
            "task": "latent",
            "seed": 1,
            "sizes": [2, 4, 8],
            "repeats": 3,
            "batch_size": 2,
            "bootstrap": 20,
            "permutations": 99,
            "alpha": 0.05,
        },
    }
    dest = tmp_path / "B1_pop_17"
    dest.mkdir()
    evaluator = LatentEvaluator(cfg)
    evaluator.evaluate(SimpleNamespace(encoder=Encoder()), data, 17, dest, "cpu")
    rows = json.loads((dest / "scores.json").read_text())
    evaluate(Encoder(), data, cfg, tmp_path, "cpu")
    assert rows == json.loads((tmp_path / "scores.json").read_text())
    assert len(rows) == 9
    with np.load(tmp_path / "draws.npz") as draws:
        assert set(draws.files) == {"line0_condition0", "line0_condition2"}
        for row in rows:
            assert row["labels"] == ["a", "z"] and row["hits"] == [1, 1]
            means = np.stack(
                [
                    x[draws[k][:, row["repeat"], : row["cells"]]].mean(1).flatten()
                    for k in sorted(draws.files)
                ]
            )
            np.testing.assert_allclose(row["distances"], (means[:, 0, None] - means[:, 1]) ** 2)

    manifest = {"datasets": [{"name": "a", "reports": {"B1": {"candidates": list(line.test)}}}]}
    report = evaluator.report(tmp_path, tmp_path, manifest)
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert report["test"]["cells"] == 8
    assert report["test"]["permutations"] == 99
    assert [row["cells"] for row in report["overall"]] == [2, 4, 8]
    for row in report["overall"]:
        assert row["recall_at_1"] == 1 and row["chance"] == 0.5
        assert row["ci_low"] == row["gap"] == row["ci_high"] == 0.5
