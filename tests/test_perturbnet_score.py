"""Check the PerturbNet normalization and the published Table 4 aggregation."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import perturbnet


def _population():
    rng = np.random.default_rng(23)
    x = rng.poisson(3.0, (14, 60)).astype(np.float64)
    x[0, :50] = 0
    x[2, :] = 0
    x[1, 59] = 1e5
    test = {"B": np.arange(7, 14), "A": np.arange(7)}
    draw = {"A": np.arange(3), "B": np.arange(7, 11)}
    genes = np.stack([np.arange(50), np.arange(10, 60)])
    data = SimpleNamespace(
        x=np.log1p(x), test=test, eval_genes=genes, table4=frozenset(["A"])
    )
    return SimpleNamespace(data=data, inputs=[draw], cells=4)


def _expected(real, candidate):
    def mean(x):
        abundance = np.expm1(x)
        valid = abundance[abundance.sum(axis=1) > 0]
        return np.log1p(1e4 * valid / valid.sum(axis=1, keepdims=True)).mean(axis=0)

    reference = mean(real)
    diff = reference - mean(candidate)
    return 1 - (diff**2).sum() / ((reference - reference.mean()) ** 2).sum()


@pytest.mark.parametrize("generate", [False, True])
def test_rescale_within_genes_and_drop_zero_rows(generate, tmp_path):
    pop = _population()
    pred = np.random.default_rng(1).uniform(0, 2, (2, 4, 60)) if generate else None
    scores = perturbnet.evaluate(pop, pred, tmp_path, 0)
    assert tuple(scores) == perturbnet.METRICS
    assert json.loads((tmp_path / "coverage.json").read_text()) == {
        "total": 2,
        "valid": 2,
        "table4": 1,
    }
    with (tmp_path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["in_table4"] for row in rows] == ["1", "0"]
    assert int(rows[0]["reference_used_all"]) == 6
    assert int(rows[0]["reference_used_50"]) == 5
    assert int(rows[0]["candidate_used_50"]) == (4 if generate else 1)
    for i, row in enumerate(rows):
        label = row["condition"]
        real = pop.data.x[pop.data.test[label]]
        candidate = pop.data.x[pop.inputs[0][label]] if pred is None else pred[i]
        de = pop.data.eval_genes[i]
        assert float(row["r2_all"]) == pytest.approx(_expected(real, candidate))
        assert float(row["r2_50"]) == pytest.approx(
            _expected(real[:, de], candidate[:, de])
        )
    assert scores["median_r2_50"] == scores["mean_r2_50"] == float(rows[0]["r2_50"])
    assert scores == perturbnet.pooled_scores([tmp_path / "results.csv"])


def test_large_decoder_values_do_not_overflow():
    x = np.array([[1000.0, 999.0, 0.0]])
    with np.errstate(over="raise", invalid="raise"):
        actual, n = perturbnet._profile(x)
    assert n == 1
    ratios = np.array([1, np.exp(-1), 0])
    np.testing.assert_allclose(actual, np.log1p(1e4 * ratios / ratios.sum()))


@pytest.mark.parametrize("invalid", [-0.1, np.inf, np.nan])
def test_invalid_expression_rejected(invalid):
    with pytest.raises(ValueError, match="nonnegative"):
        perturbnet._profile([[invalid, 0, 1]])


def test_empty_de_set_fails_instead_of_reporting_sentinel(tmp_path):
    pop = _population()
    pred = np.ones((2, 4, 60))
    pred[0, :, :50] = 0
    with pytest.raises(ValueError, match="condition A: No positive cells"):
        perturbnet.evaluate(pop, pred, tmp_path, 0)


def test_pool_conditions_before_aggregation(tmp_path):
    paths = [tmp_path / f"split{i}.csv" for i in (1, 2)]
    header = "condition,in_table4,r2_all,r2_50\n"
    paths[0].write_text(header + "A,1,-1,-2\nB,1,0,0\nC,0,-3,-5\n")
    paths[1].write_text(header + "A,1,1,0.5\n")
    scores = perturbnet.pooled_scores(paths)
    assert scores == {
        "median_r2_all": 0.0,
        "mean_r2_all": 0.0,
        "median_r2_50": 0.0,
        "mean_r2_50": -0.5,
    }
    all_rows = perturbnet.pooled_scores(paths, table4_only=False)
    assert all_rows["mean_r2_all"] == pytest.approx(-0.75)
    assert all_rows["median_r2_50"] == pytest.approx(-1)
    paths[0].write_text(header + "A,1,0.1,0.5\nA,1,0.1,0.5\n")
    with pytest.raises(ValueError, match="Invalid PerturbNet condition"):
        perturbnet.pooled_scores(paths)
