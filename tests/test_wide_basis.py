import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.wide_basis import Coverage, frame, partition
from tests.test_beta_allocation import parent as parent


@pytest.mark.parametrize("n", [511, 512, 186, 2281])
def test_frames(n):
    a = frame(16, n)
    np.testing.assert_allclose(a @ a.T, np.eye(16), atol=2e-12)
    np.testing.assert_allclose((a * a).sum(0), 16 / n, atol=2e-12)
    assert abs((a[:, 0] @ a[:, 1:]) * (n / 16)).max() < 0.99999


@pytest.mark.parametrize("method", ["equal", "tilt", "wide"])
def test_block_sizes(method):
    for n in [18080, 18788, 18834]:
        v = np.linspace(1.0, 0.0, n) ** 4
        for k in [64, 256, 512, 768, 1024, 1280]:
            r, t = partition(v, k, method).T
            assert (
                r.sum() == k and t.sum() == n and (t > r + 1).all() and t.max() < 3000
            )


def test_constraints(parent, tmp_path):
    m, t, _ = parent
    b = m.field.codec.model.codec
    for method in ["equal", "tilt", "wide"]:
        c = Coverage.make(b, 64, method)
        assert c.n_mean == 64 + b.extra.shape[1]
        q = t["full"][:4, 0]
        z = c.take(q)
        y = c.restore_mean(z, clip=False)
        np.testing.assert_allclose(c.combine(y, z[..., c.depth_index :]), z, atol=2e-5)
        u = c.unobserved(y)
        np.testing.assert_allclose(c.unobserved(u), u, atol=1.0e-8)
        c.save(tmp_path / "cover.npz")
        a = Coverage.load(tmp_path / "cover.npz", c.ref)
        np.testing.assert_allclose(a.take(q), z, atol=1e-6)
        np.testing.assert_allclose(a.restore_mean(z, clip=False), y, atol=1e-6)
