import numpy as np

from src.nn.pop_fm.omega.mixed import Mixed, operator, pursue, settings
from src.nn.pop_fm.psi.allocation import Allocated
from tests.test_psi import parent as parent


def test_sparse():
    rng = np.random.default_rng(22800)
    w = operator(128, 256)
    np.testing.assert_allclose(w @ w.T, np.eye(128), atol=1.0e-10)
    x = rng.normal(size=(10, 256))
    x[:, :6] -= 40
    z = x @ w.T
    y = pursue(z, w, np.full_like(x, 45.0))
    assert np.mean(abs(y[:, :6] - x[:, :6])) < 2
    np.testing.assert_allclose(y @ w.T, z, atol=1e-10)


def test_equivalent(parent, tmp_path):
    m, t, _ = parent
    b = Allocated.build(m.field.codec.model.codec, "blend", np.full(8, 24))
    for key in settings:
        u = Mixed.make(b, key)
        assert u.n_mean == b.n_mean
        z = u.take(t["full"])
        y = u.restore_mean(z, clip=False)
        np.testing.assert_allclose(u.combine(y, z[..., u.depth_index :]), z, atol=5e-5)
        np.testing.assert_allclose(
            y[0, 0], u.restore_mean(z[0, 0], clip=False), atol=1e-6
        )
        u.save(tmp_path / "m.npz")
        v = Mixed.load(tmp_path / "m.npz", u.ref)
        np.testing.assert_allclose(v.take(t["full"]), z)
        np.testing.assert_allclose(v.restore_mean(z, clip=False), y)
