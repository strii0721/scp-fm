import numpy as np
import pytest

from src.nn.pop_fm.beta.template import encode
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.compact.moments import Margins, modes


@pytest.mark.parametrize("mode", modes)
def test_marginal_residuals(tmp_path, mode):
    rng = np.random.default_rng(181)
    g = 17
    x = rng.poisson(np.linspace(0.3, 5, g), size=(68, 48, g))
    truth = np.vstack([np.r_[encode(pad(v)), rng.normal(size=2)] for v in x])
    ref = Readout.fit(truth[:64], g, 1)
    u = ref.expand(ref.take(truth))
    m = Margins.fit(truth[:64], u[:64], ref, mode).prefix(9)
    m.save(tmp_path / "m.npz")
    op = Margins.load(tmp_path / "m.npz")
    sample = x[-1]
    z = op.encode(sample)
    np.testing.assert_allclose(z, m.take(truth[-1]), atol=2e-4)
    np.testing.assert_array_equal(z, op.features(sample).mean(0).astype("f"))
    np.testing.assert_array_equal(z, op.encode(sample[::-1]))
    np.testing.assert_allclose(
        z, (op.encode(sample[:12]) + 3 * op.encode(sample[12:])) / 4, atol=2e-4
    )
    np.testing.assert_allclose(z, op.encode(np.tile(sample, (2, 1))), atol=2e-4)
    v = op.apply(u, op.take(truth))
    rest = np.setdiff1d(
        np.arange(v.shape[1]), np.r_[op.indices + g, op.indices + 2 * g]
    )
    np.testing.assert_array_equal(v[:, rest], u[:, rest])
    np.testing.assert_allclose(op.apply(u[-1], m.take(truth[-1])), v[-1], atol=1.0e-8)
    p, s = v[:, op.indices + g], v[:, op.indices + 2 * g]
    assert ((p >= 0) & (p <= 1)).all() and np.all(
        s * p + 1.0e-7 >= v[:, op.indices] ** 2
    )
    assert np.all(np.diff(op.benefit) <= 0)
    assert np.isfinite(v).all()
    with pytest.raises(ValueError):
        op.prefix(10)
    with pytest.raises(ValueError):
        op.apply(u[-1], np.full(9, np.nan))
    with pytest.raises(ValueError):
        op.encode(sample[:, :-1])
