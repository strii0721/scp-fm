import numpy as np
import pytest

from src.nn.sc_fm.transfer import (
    descriptors,
    fit_weights,
    moments,
    objective,
    operators,
    prepare_grams,
)


def test_masked_queries_and_centering():
    rng = np.random.default_rng(15502)
    n = 22
    bank = [
        dict(
            values=rng.normal(size=(11, 2, 2, n)),
            reliability=rng.random((2, n)),
            usable=np.arange(n) > 0,
        )
        for _ in range(4)
    ]
    g, used = descriptors(bank, rng.normal(size=(n, 6)))
    assert not used[0].any()
    grams = prepare_grams(g)
    fit = np.arange(15)
    q = np.arange(15, n)
    v = rng.normal(size=(15, n))
    _, a = operators(grams, v, fit, q)
    np.testing.assert_allclose(a.sum(-1), 0.0, atol=1.0e-10)
    with pytest.raises(ValueError):
        operators(grams, v, fit, np.array([3]))


def test_objective():
    rng = np.random.default_rng(15504)
    q = np.linalg.qr(rng.normal(size=(19, 8)))[0]
    z = rng.normal(size=(4, 3, 7, 8))
    y = 0.5 * z[1] @ q.T + 0.2 * z[2] @ q.T
    a = moments(z, y, q, [np.arange(len(q))])[0]
    w = fit_weights(a, penalty=0.0)
    np.testing.assert_allclose(w, [0.0, 0.5, 0.2, 0.0], atol=1.0e-5)
    assert abs(objective(a, w)) < 1.0e-7
    assert fit_weights(a, [0, 2])[1] == 0.0
