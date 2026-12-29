import numpy as np

from src.evaluation.pop_fm.energy_budget import metrics


def test_rank_and_support_errors():
    rng = np.random.default_rng(201)
    a = rng.random((25, 34))
    x = a - a.mean(0)
    q = np.linalg.qr(rng.normal(size=(34, 6)))[0]
    w = [2, 6, 12, 34]
    energy, v = metrics(a, q, np.arange(34), w)
    for j in range(2):
        y = x @ q[:, : w[j]] @ q[:, : w[j]].T
        np.testing.assert_allclose(np.linalg.norm(x - y) / 5, v[0, j, 1])
        y *= np.linalg.norm(x) / np.linalg.norm(y)
        np.testing.assert_allclose(np.linalg.norm(x - y) / 5, v[0, j, 2])
    assert v[1, 1, 1] <= v[0, 1, 1]
    assert energy > 0
    np.testing.assert_allclose(v[1:, -1, 1:], 0.0, atol=1.0e-6)
    for i, k in enumerate(w):
        y = np.zeros_like(x)
        ix = np.argsort(-(x * x), axis=1)[:, :k]
        np.put_along_axis(y, ix, np.take_along_axis(x, ix, axis=1), axis=1)
        y -= y.mean(0)
        y *= np.linalg.norm(x) / np.linalg.norm(y)
        np.testing.assert_allclose(np.linalg.norm(x - y) / 5, v[-1, i, 2], atol=1.0e-6)
