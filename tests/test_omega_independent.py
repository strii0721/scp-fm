import numpy as np
import pytest

from src.nn.pop_fm.omega.independent import (
    draw_noise,
    law,
    quantile_table,
    retarget,
    truncation,
)


def test_retarget():
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 9, 12))
    x = a @ a.T
    y = b @ b.T
    u = retarget(x, y)
    np.testing.assert_allclose(u, u.T, atol=1e-12)
    np.testing.assert_allclose(u.T @ x @ u, y, atol=1e-10)
    assert np.linalg.eigvalsh(u).min() > 0
    p = retarget(x, np.zeros_like(y))
    assert np.all(p == 0)


def test_truncation():
    rng = np.random.default_rng(341)
    wa, wb = rng.normal(scale=0.18, size=(2, 8, 5))
    h = rng.normal(size=(180000, 8)) * np.arange(1, 9) / 4
    a, b, s, t, r = law(np.diag((np.arange(1, 9) / 4) ** 2), wa, wb)
    u = (h @ wa + rng.normal(size=(len(h), 5)) * a) / s
    v = (h @ wb + rng.normal(size=(len(h), 5)) * b) / t
    p = np.linspace(0.1, 0.9, 5)
    cut, center, sd = truncation(p, r)
    take = u > cut
    np.testing.assert_allclose(take.mean(0), p, atol=0.004)
    np.testing.assert_allclose(v.mean(0, where=take), center, atol=0.02)
    np.testing.assert_allclose(v.std(0, where=take), sd, atol=0.02)


def test_noise():
    for x, y in zip(draw_noise(16, 13, 17), draw_noise(3, 13, 17), strict=True):
        np.testing.assert_array_equal(x[:3], y)
    with pytest.raises(ValueError):
        draw_noise(0, 1, 0)
    table = quantile_table(np.array([[1, 2, 3], [1, 4, 5], [1, 6, 7]]))
    np.testing.assert_allclose(table.std(0), 1, atol=1e-6)
    np.testing.assert_allclose(table.mean(0), 0, atol=1e-6)
