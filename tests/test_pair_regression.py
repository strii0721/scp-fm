import numpy as np

from src.nn.sc_fm.pair_regression import assess, design, fit


def test_heldout():
    rng = np.random.default_rng(330)
    n, g = 19, 64
    idx = rng.choice(g, n, replace=False)
    x = design(rng.normal(size=(n, g, 7)), rng.uniform(size=(g, 3)), idx)
    means = rng.normal(size=(n, g))
    w = rng.uniform(size=n)
    fitidx = np.arange(14)
    q = np.arange(14, 19)
    a, p, r = fit(fitidx, q, idx, w, means, x)
    means[q] = 1e6
    w[q] = 123
    b, s, u = fit(fitidx, q, idx, w, means, x)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(p, s)
    np.testing.assert_array_equal(r, u)
    np.testing.assert_allclose(p[:, np.arange(len(q)), idx[q]], 0)
    y = means[q] - a
    result = assess(y, p, idx[q], r)
    y[np.arange(len(q)), idx[q]] = 0
    np.testing.assert_allclose(result[..., 0], ((p - y) ** 2).sum(2))
