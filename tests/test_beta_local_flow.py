import numpy as np

from src.nn.pop_fm.beta.local import centered
from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.scp_fm.chi import feasible


def test_local_projection():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(520, 8))
    s = DepthLocal.fit(x, x - x.mean(0))
    a = x[:128] + 0.55
    v = s.vector(a)
    mu, cov = centered(a)
    np.testing.assert_allclose(feasible(v, mu, cov), v, atol=1e-9)
    for mode in [0.0, 0.01, 0.5, 20.0]:
        u = feasible(rng.normal(size=256) * mode, mu, cov)
        y = u[32:].reshape(16, 14)
        p = y[:, 0]
        assert p.min() >= 0
        np.testing.assert_allclose(p.sum(), 1.0)
        q = y[:, 1:9]
        np.testing.assert_allclose(q.sum(0), mu, atol=1e-7)
        between = q.T @ (q / p[:, None].clip(1e-12)) - np.outer(mu, mu)
        assert np.linalg.eigvalsh(cov - between).min() > -1e-8
        t = y[:, 9:14] * 2 + p[:, None]
        assert np.min(t - q[:, 1:6] ** 2 / p[:, None].clip(1e-12)) > -1e-8
        np.testing.assert_allclose(t.sum(0), (np.diag(cov) + mu**2)[1:6], atol=1e-7)
