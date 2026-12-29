import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.subspace import Subspace, channels, sample_axes


def example():
    rng = np.random.default_rng(19)
    n, d, g = 12, 5, 48
    m = rng.uniform(0.01, 0.1, (n, d, g))
    x = np.concatenate([m, 2 * m, 0.6 * m], -1)
    a = x + rng.normal(size=x.shape) * 0.001
    mu = m.mean((0, 1))
    op = Curve(
        mu,
        mu * 0.1,
        mu * 2,
        mu * 0.6 - mu**2,
        10.0,
        np.array([-2.0, 1.0]),
        np.ones(2),
        np.ones(2),
    )
    return x, a, rng.normal(size=(n, d, 7)), np.arange(n), op


@pytest.mark.parametrize("both", [False, True])
def test_subspace_no_side_channel(tmp_path, both):
    x, a, f, idx, c = example()
    z = Subspace.fit(x, a, f, idx, c, 7, both).shorten(4)
    assert z.width == 4
    z.save(tmp_path / "op.npz")
    q = Subspace.load(tmp_path / "op.npz")
    y = x[:, 1:].mean(1)
    np.testing.assert_allclose(q.take(y), z.take(x[:, 1:]).mean(1), atol=1e-10)
    np.testing.assert_allclose(z.axes.T @ z.axes, np.eye(4), atol=1e-10)
    base = a[:, 1]
    r = q.take(y) - q.take(base)
    pred = f[:, 1]
    delta = z.correction(r, pred, "project")
    np.testing.assert_allclose(delta @ z.axes, r, atol=1e-10)
    for kind in ["center", "regress", "project", "half", "raw", "adapt"]:
        obs = q.restore(base, r, pred, kind, 0.0)
        np.testing.assert_allclose(obs[0], q.restore(base[0], r[0], pred[0], kind, 0.0))
        np.testing.assert_array_equal(obs[:, : len(c.mean)], base[:, : len(c.mean)])
        if kind in ["regress", "center"]:
            np.testing.assert_array_equal(obs, q.restore(base, 5 * r, pred, kind, 0.0))
    np.testing.assert_allclose(
        channels(y, c.mean, both), channels(x[:, 1:], c.mean, both).mean(1)
    )


def test_rank_guard():
    for k in [0, 1, 5]:
        with pytest.raises(ValueError):
            sample_axes(np.zeros((5, 8)), k)
