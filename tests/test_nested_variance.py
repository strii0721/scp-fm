import numpy as np
import pytest

from src.evaluation.pop_fm.nested_variance import components


def test_extremes():
    x = np.array([[1.0, 2.0], [2.0, -2.0]])
    v = 17 / 2
    a = np.repeat(x[:, None], 2, axis=1)
    np.testing.assert_allclose(components(x, a), [0, v, v, v, 0, 0, 2 * v])
    y = a + np.array([1.0, -2.0])
    np.testing.assert_allclose(components(x, y), [0, v, v, v, 5, 5, 2 * v + 5])
    np.testing.assert_allclose(components(x, np.ones_like(a))[:3], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        components(x, a[:, :1])


def test_simulation():
    rng = np.random.default_rng(263)
    x = rng.normal(size=(2, 100000))
    y = 2 * x[:, None, :] + rng.normal(size=(2, 2, x.shape[-1])) * 3 + 5
    a = components(x, y) / x.shape[-1]
    np.testing.assert_allclose(a, [9, 4, 13, 1, 25, 35, 39], rtol=0.025)


def test_relabel_draws():
    rng = np.random.default_rng(26303)
    x = rng.normal(size=(2, 6, 5))
    y = rng.normal(size=(2, 2, 6, 5))
    a = components(x, y)
    y[1] = y[1, ::-1].copy()
    np.testing.assert_allclose(a, components(x, y))
    np.testing.assert_allclose(a, components(x[::-1], y[::-1]))
