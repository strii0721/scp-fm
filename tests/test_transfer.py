import numpy as np
import pytest

from src.evaluation.pop_fm.transfer import moments, projected, residual_axes


def test_pair_decomposition():
    rng = np.random.default_rng(203)
    a = rng.normal(size=(25, 7))
    b = a + rng.normal(size=a.shape)
    c = moments(np.stack([a, b, a, a * 0, 2 * a + 5], 1)).mean(0)
    np.testing.assert_allclose(c[0, 0], 0)
    np.testing.assert_allclose(c[0, 1], c[0, 2])
    np.testing.assert_allclose(c[0, 7], c[2, 7] / 2)
    np.testing.assert_allclose(c[1, 7], 0)
    np.testing.assert_allclose(c[2, 8], 4 * c[2, 3])
    with pytest.raises(ValueError):
        moments(a)


def test_unseen_projections():
    rng = np.random.default_rng(203)
    a = rng.normal(size=(96, 48))
    q = rng.normal(size=(48, 5))
    w = residual_axes(a, q, 8)
    np.testing.assert_allclose(q.T @ w, 0, atol=1e-10)
    p = projected(a @ w, "r")
    d = projected(a[::-1] @ w + 1, "r")
    for k, v in p.items():
        np.testing.assert_allclose(v, d[k], atol=1e-10)
