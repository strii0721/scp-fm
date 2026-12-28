import numpy as np
import pytest

from src.nn.sc_fm.single import integerize, integrate, normal_equations


def test_cross_covariance_field():
    rng = np.random.default_rng(84)
    x = rng.normal(size=(256, 5))
    y = 0.25 * x + rng.normal(size=x.shape) * np.arange(1, 6)
    a = x.T @ x
    b = y.T @ y
    h = x.T @ y
    for t in [0, 0.23, 0.57, 1]:
        r = (1 - t) * x + t * y
        c, v = normal_equations(a, b, h, t)
        np.testing.assert_allclose(c, r.T @ r, atol=1e-10)
        np.testing.assert_allclose(v, r.T @ (y - x), atol=1e-10)
    q = integrate(a, b, h, 256)
    np.testing.assert_allclose(q.T @ a @ q, b, rtol=1.0e-4)
    np.testing.assert_allclose(integrate(a, a, a), np.eye(5))


def test_integerization():
    x = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 3.0]])
    ld = np.log([125, 63])
    samples = np.stack([integerize(x, ld, j) for j in range(250)])
    assert samples.min() >= 0
    np.testing.assert_allclose(
        samples.mean(0), x / x.sum(1, keepdims=True) * np.array([[125], [63]]), atol=0.1
    )
    np.testing.assert_array_equal(samples.sum(-1), np.tile([125, 63], (250, 1)))
    with pytest.raises(ValueError):
        integerize(x * 0, ld, 2)
