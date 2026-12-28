import numpy as np

from src.nn.sc_fm.pair_context import describe, split


def test_pair_context():
    r = np.random.default_rng(11)
    x = r.poisson(r.uniform(0, 1, (250, 185)))
    x[:, 101] = 0
    cols = np.array([158, 7, 59, 101, 182])
    a, b = describe(x, cols, 11, verify=True)
    u, v = describe(x, cols[[3, 2, 0]], 11, chunk=50, verify=True)
    np.testing.assert_allclose(a[[3, 2, 0]], u, atol=1e-5)
    np.testing.assert_allclose(b, v, atol=1e-6)
    assert (a[3] == 0).all()
    assert (a[np.arange(len(cols)), cols] == 0).all()
    rows = list(split(x, cols, verify=True))
    assert not set(rows[0][0]) & set(rows[1][0])
    assert len(rows[0][0]) + len(rows[1][0]) == len(x)
