import numpy as np

from src.nn.scp_fm.tau import ShapeFlow, contrasts, logratio, softmax


def test_probability_coordinates():
    r = np.random.default_rng(2)
    q = contrasts(32)
    np.testing.assert_allclose(q.T @ q, np.eye(32), atol=1e-8)
    p = softmax(r.normal(size=(100, 256)))
    np.testing.assert_allclose(softmax(logratio(p, smooth=0)), p, atol=1e-8)
    x = softmax(r.normal(size=(32, 8, 256)))
    f = ShapeFlow.fit(p, x, np.ones(32) / 32)
    v = f.transport(p, np.zeros(256))
    assert np.min(v) > 0 and np.all(v.reshape(100, 8, 32).sum(-1) < 1)
    np.testing.assert_allclose(v[0], f.transport(p[0], np.zeros(256)))
