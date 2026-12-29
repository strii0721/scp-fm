from dataclasses import replace

import numpy as np

from src.nn.pop_fm.beta.compact.coverage import axes, fit_basis
from src.nn.pop_fm.beta.compact.row_space import RowSpace
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from tests.test_beta_allocation import parent as parent


def test_subspace():
    x = np.random.default_rng(1).normal(size=(60, 85))
    q = axes(x, 13)
    v = np.linalg.svd(x, full_matrices=False)[2][:13]
    np.testing.assert_allclose(v.T @ v, q @ q.T, atol=1e-9)


def test_orthogonal(parent):
    m, t, _ = parent
    b = Allocated.build(
        m.field.codec.model.codec, "blend", np.array([0, 4, 8, 12, 16, 24, 32, 64])
    )
    r = replace(b, extra=np.zeros((512, 0)))
    raw = np.tile(t["full"], (8, 2, 1))
    raw = raw + np.random.default_rng(2).normal(size=raw.shape) * 0.01
    for method in ["signal16", "pool16"]:
        u = fit_basis(b, raw, np.arange(len(raw)), t["controls"], method)
        p = RowSpace(r)
        np.testing.assert_allclose(p.project(u.extra.T), 0, atol=1e-8)
        np.testing.assert_allclose(u.extra.T @ u.extra, np.eye(16), atol=1e-7)
        z = u.take(raw[0])
        v = u.restore_mean(z, clip=False)
        np.testing.assert_allclose(u.combine(v, z[:, u.depth_index :]), z, atol=3.0e-5)
