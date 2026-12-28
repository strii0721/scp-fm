import numpy as np
import pytest

from src.nn.sc_fm.contexts import combine, crossfit, estimator, grid
from src.nn.sc_fm.nu_condition import predict


def test_held_out_contexts():
    rng = np.random.default_rng(96)
    n = 30
    q = 80
    y = rng.normal(size=(n, 10))
    x = rng.normal(size=(q, 6))
    profiles = rng.normal(size=(n, q))
    bank = dict(
        h1=x, other=[x], idx=np.arange(n), profiles=profiles, abundance=x, shape=x
    )
    weights = np.ones(n) / n
    blocks = np.array_split(np.arange(y.shape[1]), 5)
    a, b, w, e, r = crossfit(bank, weights, y, blocks)
    assert np.all(np.diagonal(w, axis1=-2, axis2=-1) == 0)
    assert np.allclose(w.sum(-1), 1)
    direct = combine(w[0], y, blocks, b)
    for j, idx in enumerate(blocks):
        np.testing.assert_allclose(
            ((direct[:, idx] - y[:, idx]) ** 2).sum(1), e[0, b[j], :, j]
        )
    query = np.arange(n, n + 7)
    table = estimator(bank, bank["idx"], query, weights)
    original = grid.index(("profile", "linear", 3.0, 0.5))
    base = predict(
        None, profiles, bank["idx"], y - y.mean(0), query, "profile", "linear", 3.0
    )
    np.testing.assert_allclose(table[original] @ y - y.mean(0), base * 0.5, atol=1e-9)
    with pytest.raises(ValueError):
        estimator(bank, bank["idx"], bank["idx"][:3], weights)
