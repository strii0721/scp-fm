from dataclasses import replace

import numpy as np

from src.nn.pop_fm.beta.compact.gate import Gate, Gated, candidates, records
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from tests.test_beta_allocation import parent as parent


def test_gate(parent, tmp_path):
    model, a, _ = parent
    b = replace(
        Allocated.build(
            model.field.codec.model.codec,
            "blend",
            np.array([0, 4, 8, 12, 16, 24, 32, 64]),
        ),
        strategy="pair",
    )
    data = a["full"][:, :2]
    n = len(b.avg)
    active = np.zeros((*data.shape[:2], n), bool)
    active[..., b.order[b.exact]] = True
    x, g, q = records(b, data, active)
    x1, g1, q1 = records(b, data, ~active)
    np.testing.assert_array_equal(x, x1)
    np.testing.assert_allclose(g[:, 0], g1[:, 0])
    np.testing.assert_allclose(g[:, 0], g[:, 1] + g1[:, 1], rtol=1e-5, atol=1e-6)
    assert q.any() and q1.all()
    r = np.random.default_rng(900)
    d = x.shape[-1]
    gate = Gate(
        np.zeros(d),
        np.ones(d),
        r.normal(size=(4, d)),
        np.zeros(4),
        r.normal(size=(4, 4)),
        np.zeros(4),
        r.normal(size=(3, 4)),
        np.zeros(3),
    )
    gate.save(tmp_path / "gate.npz")
    u = Gated.of(b, Gate.load(tmp_path / "gate.npz"))
    z = b.take(data)
    v = u.restore_mean(z, clip=False)
    np.testing.assert_allclose(b.combine(v, z[..., b.depth_index :]), z, atol=3e-5)
    np.testing.assert_allclose(v[0, 1], u.restore_mean(z[0, 1], clip=False), atol=3e-6)
    np.testing.assert_allclose(
        u.restore_mean(z, correct=False), b.restore_mean(z, correct=False)
    )
    for lo, hi, stack, feat in candidates(b, z, b.base_value(z)):
        np.testing.assert_allclose(gate(feat).sum(-1), 1, atol=1e-7)
