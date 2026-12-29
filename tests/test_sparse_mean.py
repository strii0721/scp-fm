from dataclasses import replace

import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.sparse_mean import probabilities, robust_scale, settings
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from tests.test_beta_allocation import parent as parent


@pytest.mark.parametrize("mode", settings)
def test_measured_coordinates(parent, tmp_path, mode):
    m, a, x = parent
    b = m.field.codec.model.codec
    ranks = np.array([0, 4, 8, 12, 32, 64, 16, 24])
    new = replace(Allocated.build(b, "blend", ranks), strategy="sparse_" + mode)
    z = new.take(a["full"])
    ans = new.restore_mean(z, clip=False)
    np.testing.assert_allclose(
        new.combine(ans, z[..., new.depth_index :]), z, atol=3e-5
    )
    fname = tmp_path / "s.npz"
    new.save(fname)
    obj = Allocated.load(fname, new.ref)
    np.testing.assert_allclose(
        obj.restore_mean(z[0, 0], clip=False), ans[0, 0], atol=2e-6
    )
    if mode == "single":
        prev = replace(new, strategy="posterior")
        np.testing.assert_allclose(prev.restore_mean(z, clip=False), ans, atol=1e-6)


def test_stable():
    p = np.array([[-1.0e10, 1.0e10, 1.0e10, 1.0e10, 1.0e10, 1.0e10]])
    for mode in ("global", "cap3"):
        v = probabilities(p, mode)
        assert np.isfinite(v).all() and (v >= 0).all()
        np.testing.assert_allclose(v.sum(), 1 if mode == "global" else 3)
    np.testing.assert_array_equal(robust_scale(p[:, :0]), np.ones((1, 1)))
    with pytest.raises(ValueError):
        robust_scale(p.ravel())
