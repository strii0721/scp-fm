from itertools import combinations

import numpy as np

from src.nn.pop_fm.beta.compact import Graph
from src.nn.pop_fm.beta.compact.diagonal import axes, fit_graph, jacobi, schedule


def test_jacobi():
    rng = np.random.default_rng(110)
    for n in [5, 8, 9]:
        pairs = [(int(i), int(j)) for a, b in schedule(n) for i, j in zip(a, b)]
        assert sorted(tuple(sorted(p)) for p in pairs) == list(
            combinations(range(n), 2)
        )
        u = np.linalg.qr(rng.normal(size=(n, n)))[0]
        a = rng.normal(size=(20, n))
        x = (u * a[:, None, :]) @ u.T
        r, s = jacobi(x, 16)
        assert np.diff(s).min() >= -1e-7
        np.testing.assert_allclose(s[-1], (x * x).sum(), rtol=1e-6)
        np.testing.assert_allclose(r.T @ r, np.eye(n), atol=1e-8)
        off = r.T @ x @ r
        np.testing.assert_allclose(
            (np.diagonal(off, axis1=1, axis2=2) ** 2).sum(), s[-1]
        )


def test_graph_rotation():
    rng = np.random.default_rng(125)
    x = rng.normal(size=(25, 32, 17))
    cov = x.swapaxes(1, 2) @ x / 32
    ordered = np.roll(cov, (1, 1), (1, 2))
    for rule in ["ordered", "energy", "joint", "robust"]:
        u = axes(ordered, rule)
        for k in [8, 11, 16]:
            g = fit_graph(ordered, 3, k, u)
            m = g.approximate(cov)
            assert np.linalg.eigvalsh(m).min() >= -1e-9
            if k == 16:
                np.testing.assert_allclose(m, cov, atol=1e-8)
            if rule == "ordered":
                base = Graph.learn(cov, 3, k, k)
                np.testing.assert_allclose(m, base.approximate(cov), atol=1e-9)
