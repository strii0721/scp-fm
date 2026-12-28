"""Regression tests for the CellFlow Norman scoring protocol."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.decomposition import TruncatedSVD

from src.evaluation.benchmarks import cellflow


def _population():
    rng = np.random.default_rng(82)
    x = rng.uniform(0, 3, size=(20, 13)).astype(np.float32)
    groups = dict(zip("abcd", cellflow.GROUPS, strict=True))
    test = {k: np.arange(i * 5, i * 5 + 5) for i, k in enumerate(groups)}
    draw = {k: ix[:3] for k, ix in test.items()}
    pcs = np.linalg.qr(rng.normal(size=(13, 10)))[0]
    data = SimpleNamespace(x=x, groups=groups, test=test, pca=pcs)
    return SimpleNamespace(data=data, inputs=[draw], cells=3)


def test_cellflow_centered_pca_reuses_reserved_controls():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(75, 36)).astype("f")
    original = x.copy()
    train = np.arange(45)[::-1]
    valid = np.arange(45, 65)
    test = np.arange(60, 75)
    observed = cellflow.fit_pca(x, train, valid, test)
    ref = csr_matrix(x[np.r_[0:45, 45:65, 60:75]])
    centered = np.asarray(ref - ref.mean(axis=0))
    target = TruncatedSVD(n_components=10, random_state=0).fit(centered).components_.T
    np.testing.assert_allclose(observed @ observed.T, target @ target.T, atol=1e-5)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError, match="overlap"):
        cellflow.fit_pca(x, train, np.arange(44, 65), test)


@pytest.mark.parametrize("generate", [True, False])
def test_cellflow_matches_squared_distances_and_r2(generate, tmp_path):
    pop = _population()
    preds = np.random.default_rng(9).normal(size=(4, 3, 13)) if generate else None
    scores = cellflow.evaluate(pop, preds, tmp_path, 0)
    assert tuple(scores) == cellflow.METRICS
    assert json.loads((tmp_path / "coverage.json").read_text()) == {
        "valid": 4,
        "total": 4,
    }
    assert cellflow.pooled_scores([tmp_path / "results.csv"]) == scores
    for i, (label, group) in enumerate(pop.data.groups.items()):
        a = pop.data.x[pop.data.test[label]].astype(float)
        b = preds[i] if generate else pop.data.x[pop.inputs[0][label]].astype(float)
        mu = a.mean(axis=0)
        r2 = 1 - np.sum((mu - b.mean(axis=0)) ** 2) / np.sum((mu - mu.mean()) ** 2)
        x, y = (a - 2) @ pop.data.pca, (b - 2) @ pop.data.pca
        energy = (
            2 * cdist(x, y, "sqeuclidean").mean()
            - cdist(x, x, "sqeuclidean").mean()
            - cdist(y, y, "sqeuclidean").mean()
        )
        assert scores[f"r2_{group}"] == pytest.approx(r2)
        assert scores[f"e_{group}"] == pytest.approx(energy)


def test_cellflow_pools_conditions_before_taking_median(tmp_path):
    paths = []
    for i, values in enumerate(([0.1], [0.4, 0.6, 0.9])):
        paths.append(tmp_path / f"split{i}.csv")
        with paths[-1].open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["condition", "group", "r2", "e"])
            for group in cellflow.GROUPS:
                for j, value in enumerate(values):
                    writer.writerow([f"{group}_{j}", group, value, 2 * value])
    scores = cellflow.pooled_scores(paths)
    assert scores["r2_D0"] == pytest.approx(0.5)
    assert scores["e_S"] == pytest.approx(1.0)


def test_cellflow_rejects_inconsistent_groups_and_nonfinite_predictions(tmp_path):
    pop = _population()
    with pytest.raises(ValueError, match="predictions"):
        cellflow.evaluate(pop, np.full((4, 3, 13), np.nan), tmp_path, 0)
    pop.data.groups.pop("a")
    with pytest.raises(ValueError, match="groups"):
        cellflow.evaluate(pop, None, tmp_path, 0)
