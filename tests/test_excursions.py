import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.excursions import Excursions, Reconcile, residual
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from tests.test_beta_allocation import parent as parent


def test_ties_and_symmetry():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 512))
    x[0] = 0
    x[1] = 1
    x[1, 3] = -2
    m = Excursions(512, 128, 6)
    v = m.encode(x)
    assert v.shape == (4, 128)
    np.testing.assert_allclose(m.encode(x * 3), v * 3, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(m.encode(-x)[:, :-1], -v[:, :-1])
    i, y, w, err = m.unpack(v)
    assert not w[0].any() and w[1, 0] == 1 and i[1, 0] == 3 and abs(y[1, 0] + 2) < 1e-5
    assert err.max() < 1.0e-4
    noisy = x.copy()
    noisy[1, 2] += 1e-6
    assert abs(m.encode(noisy) - v).max() < 2e-6
    with pytest.raises(ValueError):
        m.unpack(x[0])
    with pytest.raises(ValueError):
        Excursions(64, 64, 63)
    with pytest.raises(ValueError):
        m.encode(x * np.nan)


def test_null_projection_and_sparse_innovations(parent):
    m, t, _ = parent
    src = m.field.codec.model.codec
    g = len(src.avg)
    rank = np.resize([64, 32, 8, 0], g // 64)
    b = Allocated.build(src, "blend", rank, True)
    op = Reconcile(b)
    r = Excursions(g, 128, 4)
    data = t["full"][:8, 0]
    x = data[:, :g].copy()
    j = b.order[b.exact + 2]
    x[:, j] += 10
    z = b.combine(x, data[:, 3 * g :])
    y = b.restore_mean(z, clip=False)
    est = r.unpack(r.encode(residual(b, x)))
    idx = est[0]
    gram = op.gram(idx)
    for i in range(4):
        u = np.zeros_like(x, dtype=float)
        u[np.arange(len(x)), idx[:, i]] = 1
        projected = op.project(u) / b.noise
        np.testing.assert_allclose(
            np.take_along_axis(projected, idx, axis=1), gram[:, i], atol=2e-6
        )
    a = op.refine(y, b.base_value(z), est)
    np.testing.assert_allclose(b.combine(a, z[:, b.depth_index :]), z, atol=4e-5)
    assert np.linalg.norm(a[:, j] - x[:, j]) < np.linalg.norm(y[:, j] - x[:, j]) + 1e-4
    np.testing.assert_allclose(
        op.refine(y[0], b.base_value(z[0]), tuple(e[:1] for e in est)), a[0], atol=2e-6
    )
