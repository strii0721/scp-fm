import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.row_space import RowSpace, risk
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from tests.test_beta_allocation import parent as parent


def test_projector(parent):
    m, a, x = parent
    b = Allocated.build(
        m.field.codec.model.codec, "blend", np.array([0, 4, 8, 12, 16, 24, 32, 64])
    )
    n = len(b.avg)
    r = RowSpace(b)
    assert r.rank == b.depth_index
    q = np.eye(n)
    z = b.combine(q, np.zeros((n, 1226)))[:, : r.rank].astype(float)
    z -= b.combine(np.zeros(n), np.zeros(1226))[: r.rank]
    qr = np.linalg.qr(z)[0]
    y = np.random.default_rng(219).normal(size=(4, 8, n))
    v = r.project(y)
    np.testing.assert_allclose(r.project(v), v, atol=1e-10)
    np.testing.assert_allclose(v, (y @ qr) @ qr.T, atol=2e-5)
    w = risk(r, y)
    np.testing.assert_allclose(w[:, 0], w[:, 1] + w[:, 2])
    with pytest.raises(ValueError):
        r.project(y[:, :, :-1])
    with pytest.raises(ValueError):
        risk(r, y[:, :1])
