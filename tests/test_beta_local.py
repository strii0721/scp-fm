import numpy as np
import pytest

from src.nn.pop_fm.beta.local import JointShape, centered


@pytest.mark.parametrize("mode", ["local", "hist", "wave"])
def test_shape(mode):
    rng = np.random.default_rng(3)
    w = rng.normal(size=(300, 8))
    s = JointShape.fit(w, w - w.mean(0))
    x = rng.normal(size=(64, 8))
    y = rng.normal(size=(64, 8))
    d = rng.normal(size=x.shape)
    t = s.vector(y, mode)
    f, g = s.loss(x, t, mode)
    eps = 0.00005 if mode == "hist" else 1e-6
    delta = (s.loss(x + eps * d, t, mode)[0] - s.loss(x - eps * d, t, mode)[0]) / (
        2 * eps
    )
    assert abs(delta - (g * d).sum() / len(x)) < (0.0007 if mode == "hist" else 1e-6)
    np.testing.assert_allclose(
        t, 0.5 * (s.vector(y[:32], mode) + s.vector(y[32:], mode)), atol=1e-7
    )
    np.testing.assert_allclose(t, s.vector(y[::-1], mode), atol=1e-8)
    a, b = centered(y)
    z = s.solve(x, a, b, t, mode)
    np.testing.assert_allclose(z.mean(0), a, atol=1e-9)
    np.testing.assert_allclose(centered(z)[1], b, atol=1e-9)
    assert s.loss(z, t, mode)[0] < s.loss(s.solve(x, a, b), t, mode)[0]
