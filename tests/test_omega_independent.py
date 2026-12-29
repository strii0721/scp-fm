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


def test_carry():
    from src.nn.pop_fm.omega.independent import carry_detection

    rng = np.random.default_rng(250)
    q = rng.normal(size=(50, 64))
    c = q @ q.T
    u = carry_detection(c, np.eye(50), np.sqrt(c[1, 1]))
    np.testing.assert_allclose(u, np.eye(50)[:, 1], atol=1e-10)
    t = carry_detection(c, rng.normal(size=(50, 50)), 0.03)
    np.testing.assert_allclose(t @ c @ t, 0.03**2)


def test_minimum_norm():
    from src.nn.pop_fm.omega.independent import guidance

    rng = np.random.default_rng(251)
    axes = np.linalg.qr(rng.normal(size=(128, 7)))[0]
    q = np.ones(len(axes))
    x, y = guidance(axes, q * 0, q * 0.5, q, q, q, q, q, ridge=0.0)
    a = np.column_stack([q / np.sqrt(len(q)), axes]) / np.sqrt(2 * np.pi)
    b = np.column_stack([q * 0, axes]) * 0.5
    np.testing.assert_allclose(x @ a + y @ b, np.eye(8), atol=2e-7)
