import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.transfer import breakdown, contributions


def test_transfer():
    x = np.random.default_rng(91).normal(size=(3, 10, 7))
    c = np.zeros(7)
    a = breakdown(x, x, c)
    assert abs(a[..., 1:4]).max() == 0
    np.testing.assert_allclose(a[..., 4], a[..., 6])
    y = np.broadcast_to(x.mean(1, keepdims=True), x.shape)
    b = breakdown(x, y, c)
    np.testing.assert_allclose(b[..., 2], -x.var(1, ddof=1) / 10)
    np.testing.assert_allclose(b[..., 4], b[..., 3])
    g = contributions(
        x, x + 2, c, np.arange(3), {"left": np.arange(3), "right": np.arange(3, 7)}
    )
    np.testing.assert_allclose(g[:, 0], g[:, 1] + g[:, 2], atol=1e-10)
    np.testing.assert_allclose(g[:, 0], g[:, 3] + g[:, 4], atol=1e-10)
    np.testing.assert_allclose(g[:, 0, 2], 28)
    with pytest.raises(ValueError):
        breakdown(x[:, :1], x[:, :1], c)


def test_independent_mean():
    x = np.random.default_rng(92).normal(size=(4, 9, 8))
    y = np.random.default_rng(93).normal(size=x.shape)
    e = x - y
    a = breakdown(x, y, np.ones(8))
    outer = e[:, :, None] * e[:, None, :]
    np.testing.assert_allclose(a[..., 2], outer[:, ~np.eye(9, dtype=bool)].mean(1))
