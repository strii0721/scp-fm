import numpy as np
import pytest

from src.nn.pop_fm.beta.template import encode
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.curve import Curve


@pytest.mark.parametrize("kind", ["shared", "moving", "analytic"])
def test_marginal_curves(kind, tmp_path):
    rng = np.random.default_rng(183)
    g = 480
    x = np.stack(
        [
            encode(pad(rng.poisson(np.exp(np.linspace(-3, 3, g)), size=(60, g))))
            for i in range(15)
        ]
    )
    q = Curve.fit(x, g)
    q.save(tmp_path / "curve.npz")
    op = Curve.load(tmp_path / "curve.npz")
    u = x[:3].astype(float)
    u[:, 100::5][:, :8] = 0.0
    for setting in ["relative", "sigma", "all", "both", "large"]:
        y = op.apply(u, kind, setting)
        np.testing.assert_allclose(y[0], op.apply(u[0], kind, setting))
        np.testing.assert_array_equal(y[:, :g], u[:, :g])
        np.testing.assert_array_equal(y[:, 3 * g :], u[:, 3 * g :])
        p = y[:, g : 2 * g]
        assert np.isfinite(y).all() and np.all((0 <= p) & (p <= 1))
        assert (u[:, :g] ** 2 <= p * y[:, 2 * g : 3 * g] + 1.0e-5).all()
    with pytest.raises(ValueError):
        op.weight(u, "unknown")
