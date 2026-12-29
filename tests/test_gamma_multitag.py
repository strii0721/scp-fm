import numpy as np

from src.nn.pop_fm.gamma.multitag import MultiTagMoments, joint


def test_joint():
    rng = np.random.default_rng(77)
    q = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    tags = rng.normal(size=(5, 16))
    tags[0, :4] = 0
    b = (q * tags[:, None, :]) @ q.T
    u = joint(b)
    np.testing.assert_allclose(abs(u.T @ q).max(1), 1, atol=1e-6)


def test_eta():
    rng = np.random.default_rng(7)
    x = rng.uniform(0.05, 1, (128, 700))
    x[rng.random(x.shape) < 0.65] = 0
    m = MultiTagMoments(x.shape[1])
    for y in [x, x[:64], np.vstack([x, x[:1]])]:
        c = m.encode(y)
        z, p, _ = m.recover(c)
        match = z[:, None, :] - x[None, :, :]
        assert np.mean(np.min(np.mean(match**2, axis=2), axis=1)) < 1e-6
        assert abs(p.max() - (2 / 129 if len(y) == 129 else 1 / len(y))) < 1e-5
        np.testing.assert_allclose(c.flat(), m.encode(y[::-1]).flat(), atol=1e-6)
