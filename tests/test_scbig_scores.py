"""Check scBIG's rank tests, exclusions, formulae and pooled Holdout ranking."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import pearsonr, ranksums, spearmanr

from src.evaluation import scbig as sc


def test_ranksums_against_scalar_scipy():
    rng = np.random.default_rng(11)
    groups = [rng.poisson(0.3, (n, 87)).astype("f") for n in (30, 57, 130)]
    controls = rng.poisson(0.2, (347, 87)).astype("f")
    for a in [*groups, controls]:
        a[:, 0] = 0
        a[:, 1] = len(a)
        a[:, 2:12] = rng.random((len(a), 10))
    p = sc._rank_pvalues(groups, controls)
    expected = np.array(
        [
            [
                1.0 if np.std(x) == 0 and np.std(y) == 0 else ranksums(x, y).pvalue
                for x, y in zip(group.T, controls.T, strict=True)
            ]
            for group in groups
        ]
    )
    np.testing.assert_array_equal(p, expected)


def test_pds_excludes_query_targets_and_ranks_across_holdout_groups():
    # For A_ctrl, inclusion of the A gene would put B first. The double
    # perturbation C_D is the closest observation when A is removed.
    labels = ("A_ctrl", "B", "C_D")
    genes = ["A", "B", "C", "D", "E"]
    true = np.array([[1, 0, 0, 0, 0], [99, 9, 0, 0, 0], [2, 3, 0, 0, 0]], dtype="f")
    pred = true.copy()
    pred[0] = [99, 3, 0, 0, 0]
    pred[2, 2:4] = 100
    assert list(sc._pds(labels, genes, pred, true)) == [(2, 0.5), (1, 1.0), (1, 1.0)]


def test_delta_des_and_errors():
    real = np.linspace(0.1, 4, 34, dtype="f")
    pred = np.linspace(0.1, 1, 34, dtype="f")[::-1]
    ctrl = np.ones(34, dtype="f")
    sig = np.array([0, 2, 7, 21, 30, 33])
    x, y = real - ctrl, pred - ctrl
    top = np.argsort(abs(x))[-20:]
    assert (x[0] < 0) and (y[0] == 0)
    expected = [
        pearsonr(x, y).statistic,
        pearsonr(x[top], y[top]).statistic,
        np.mean((x > 0) == (y > 0)),
        np.mean((x[top] > 0) == (y[top] > 0)),
        spearmanr(
            np.log2(real[sig] / ctrl[sig]), np.log2(pred[sig] / ctrl[sig])
        ).statistic,
        0.75,
        np.linalg.norm(real - pred),
        np.mean((real - pred) ** 2),
        np.mean(abs(real - pred)),
    ]
    result = sc._score(real, pred, ctrl, sig, 0.75)
    assert tuple(result) == sc.METRICS
    assert list(result.values()) == pytest.approx(expected)
    assert sc._score(real, pred, ctrl, sig[:4], 0.75)["des"] is None
    assert sc._score(real, pred, ctrl, [], 0.75)["des"] is None


def _population():
    rng = np.random.default_rng(11)
    control = rng.random((128, 25), dtype=np.float32) + 0.1
    strong = control[:32].copy()
    strong[:, :10] += np.arange(2, 12)
    data = SimpleNamespace(
        x=np.concatenate([control, strong, control[:64]]),
        test={"C_D": np.arange(160, 224), "A_ctrl": np.arange(128, 160)},
        groups={"C_D": "double", "A_ctrl": "single"},
        control=np.arange(128),
        genes=[chr(65 + i) for i in range(25)],
    )
    return SimpleNamespace(data=data, inputs=[data.test], cells=128)


def test_coverage_order_and_cache(tmp_path, monkeypatch):
    pop = _population()
    scores = sc.evaluate(pop, None, tmp_path, 0)
    assert scores["single"]["des"] == pytest.approx(1)
    assert scores["double"]["des"] is None
    assert scores["double"]["mse"] == 0.0
    coverage = json.loads((tmp_path / "coverage.json").read_text())
    assert coverage["by_group"]["single"]["valid"] == 1
    assert coverage["by_group"]["double"]["valid"] == 0
    assert (coverage["valid"], coverage["total"]) == (1, 2)
    with (tmp_path / "results.csv").open() as f:
        a, b = csv.DictReader(f)
        assert (a["condition"], b["condition"]) == ("A_ctrl", "C_D")
        assert (a["n_de"], b["des"]) == ("10", "")
    with (tmp_path / "agg_results.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert {r["group"] for r in rows} == {"single", "double"}
    monkeypatch.setattr(sc, "_rank_pvalues", lambda *a: pytest.fail("cache miss"))
    predictions = np.stack(
        [np.tile(pop.data.x[x], (128 // len(x), 1)) for x in pop.inputs[0].values()]
    )
    second = sc.evaluate(pop, predictions, tmp_path / "generated", 0)
    for g in ("double", "single"):
        assert second[g]["mse"] < 1e-10
        assert second[g]["pds"] == 1.0


def test_bad_predictions(tmp_path):
    pop = _population()
    with pytest.raises(ValueError, match="Invalid scBIG"):
        sc.evaluate(pop, np.ones((2, 128, 24)), tmp_path, 0)
    pop.data.groups.pop("C_D")
    with pytest.raises(ValueError, match="Mismatched"):
        sc.evaluate(pop, None, tmp_path, 0)
