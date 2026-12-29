import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.cross_projection import CrossProjection, complete
from src.nn.scp_fm.log_chart import install


def inputs(rng, n=12):
    x = rng.normal(size=(6, 4, n, n)) * 0.1
    cov = x @ x.swapaxes(-1, -2)
    return cov


@pytest.mark.parametrize("rank", [0, 8, 38, 60])
def test_additive_observations_and_inverse(tmp_path, rank):
    rng = np.random.default_rng(205)
    x = inputs(rng)
    op = CrossProjection.learn(x, 4.5, rank, k=4, normalize=True, mix=0.8)
    assert op.size == 18 + rank
    op.save(tmp_path / "cross.npz")
    op = CrossProjection.load(tmp_path / "cross.npz")
    z = np.zeros((6, 4, 12 + 78))
    z[..., :12] = rng.normal(size=(6, 4, 12))
    z[..., 11] += 4.5
    mu = z[..., :12].copy()
    mu[..., -1] -= 4.5
    z = install(z, x + mu[..., None, :] * mu[..., None], 11, 4.5)
    v = op.take(z)
    np.testing.assert_allclose(v.mean(1), op.take(z.mean(1)), atol=1e-12)
    u = op.convert(v)
    np.testing.assert_allclose(op.convert(u, True), v, atol=1e-10)
    c = op.approximate(x)
    np.testing.assert_allclose(c, op.matrix(v), atol=1e-10)
    np.testing.assert_allclose(
        np.diagonal(c, axis1=-1, axis2=-2),
        np.diagonal(x, axis1=-1, axis2=-2),
        atol=1e-11,
    )
    i = np.r_[-1, 0, 1, 2]
    np.testing.assert_allclose(
        c[..., i, :][..., :, i], x[..., i, :][..., :, i], atol=1e-10
    )
    assert np.linalg.eigvalsh(c).min() > -1e-10
    if rank == 60:
        np.testing.assert_allclose(c, x, atol=1e-9)
    assert np.linalg.eigvalsh(op.matrix(op.convert(u + 0.2, True))).min() > -1e-10
    np.testing.assert_allclose(
        op.shorten(0).approximate(x[0, 0]),
        op.shorten(0).approximate(x)[0, 0],
        atol=1e-10,
    )
    with pytest.raises(ValueError):
        op.shorten(-1)


def test_degenerate_schur():
    rng = np.random.default_rng(2)
    a = np.zeros((2, 2))
    b = rng.normal(size=(4, 2))
    d = np.arange(4.0)
    y = complete(a, b, -np.eye(4), d)
    np.testing.assert_allclose(y, np.diag(np.r_[0.0, 0.0, d]))
