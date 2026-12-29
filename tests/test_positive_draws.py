import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.positive_draws import asymmetric, positive


@pytest.mark.parametrize("style", ["atom", "two", "gamma"])
def test_moments(style):
    mu = np.tile(np.array([0.0, 0.001, 0.05, 0.1]), 2000)
    sd = np.tile(np.array([0.03, 0.003, 0.05, 0.01]), 2000)
    x = positive(mu, sd, np.arange(80), style).reshape(-1, 4)
    assert np.isfinite(x).all() and x.min() >= 0 and (x[:, 0] == 0).all()
    np.testing.assert_allclose(x.mean(0), mu[:4], rtol=0.04)
    np.testing.assert_allclose(x.std(0)[1:], sd[1:4], rtol=0.05)
    np.testing.assert_array_equal(x[:2000], positive(mu, sd, [0], style).reshape(-1, 4))


def test_nonnegative_projection():
    class Noise:
        noise = np.ones(3)

    class Op:
        codec = Noise()

        def project(self, x):
            return x - x.mean(-1, keepdims=True)

    mu = np.array([0.1, 1.0, 1.0])
    value = asymmetric(
        Op(),
        mu,
        np.array([[0.6, 0.2, 0.3], [-0.6, 0.9, -0.3]]),
        np.array([True, False, False]),
    )
    assert value.min() >= 0 and value[0, 0] > 2 * mu[0]
    np.testing.assert_allclose(value.sum(1), mu.sum(), atol=1e-6)
