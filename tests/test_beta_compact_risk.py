import numpy as np

from src.nn.pop_fm.beta.compact.risk import moments, scalar, table


def test_observation_risk():
    x = np.array([0.2, 6.0, 19.0, 170.0])
    a, v = table()
    assert np.isfinite(v).all() and (v >= 0).all()
    assert (v[:, -1] < 1.0e-16).all()
    np.testing.assert_allclose(v[:, 0, 0], 1.0)
    nodes, w = np.polynomial.hermite.hermgauss(96)
    t = moments(0.25, x, -0.8, 0.55, nodes * np.sqrt(2), w / np.sqrt(np.pi))
    rng = np.random.default_rng(918)
    r = -0.8 * x + 0.55 * rng.normal(size=(150000, 4))
    u = 0.5 * r + np.sqrt(0.75) * rng.normal(size=r.shape)
    e = scalar(u, 0.25, x) - r
    np.testing.assert_allclose(t[:, 0], np.mean(e**2, 0), rtol=0.04)
    np.testing.assert_allclose(t[:, 1], np.mean(e**4, 0), rtol=0.09)
