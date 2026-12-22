import itertools

import numpy as np
import pytest

from src.evaluation.replay_ot import assignment_cost, reference_w2


def test_exact_assignment():
    a = np.random.default_rng(31).normal(size=(5, 5))
    cost = a**2
    result, cols = assignment_cost(cost)
    oracle = min(
        sum(cost[i, p[i]] for i in range(5)) / 5
        for p in itertools.permutations(range(5))
    )
    assert result == pytest.approx(oracle)
    assert sorted(cols) == list(range(5))
    with pytest.raises(ValueError):
        assignment_cost(a[:3])


def test_reference_costs_match_direct_permutations():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(14, 7))
    ids = rng.integers(len(x), size=(2, 3, 4))
    draws = rng.integers(len(x), size=(3, 9, 4))
    out = reference_w2(x, ids, draws)
    for r, k, s in np.ndindex(out.shape):
        truth = min(
            np.linalg.norm(x[ids[s, r]] - x[list(p)]) / 2
            for p in itertools.permutations(draws[r, k])
        )
        assert out[r, k, s] == pytest.approx(truth)
