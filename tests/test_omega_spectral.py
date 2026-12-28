import numpy as np
import pytest

from src.nn.pop_fm.omega.spectral import Spectrum


@pytest.mark.parametrize("mode", ["global", "first", "bands"])
@pytest.mark.parametrize("residual", [True, False])
def test_spectrum(mode, residual, tmp_path):
    rng = np.random.default_rng(451)
    v = rng.normal(size=(1000, 48))
    sp = Spectrum.fit(v, 128, mode, residual)
    x, y = v[:128], v[128:256]
    z = sp.encode(x)
    np.testing.assert_allclose(
        z, (sp.encode(x[:96]) * 3 + sp.encode(x[96:])) / 4, atol=1e-12
    )
    sp.save(tmp_path / "p.npz")
    np.testing.assert_array_equal(Spectrum.load(tmp_path / "p.npz").encode(x), z)
    dx = rng.normal(size=y.shape)
    loss, g = sp.loss(y, z)
    h = 1e-5
    d = (sp.loss(y + h * dx, z)[0] - sp.loss(y - h * dx, z)[0]) / (2 * h)
    np.testing.assert_allclose(d, (dx * g).sum() / len(y), atol=1e-8)
    for depth in (np.ones(len(y)), rng.normal(size=len(y))):
        u, t = sp.solve(y, depth, z, 1.0)
        np.testing.assert_allclose(sp.loss(u, z)[0], t.min(), atol=1e-11)
        assert t.min() < loss
        np.testing.assert_allclose(u.mean(0), y.mean(0), atol=1.0e-9)
        np.testing.assert_allclose(u.T @ u, y.T @ y, atol=1.0e-8)
        np.testing.assert_allclose(depth @ u, depth @ y, atol=1.0e-8)
    with pytest.raises(ValueError):
        sp.solve(y, depth, z[:-1])
    with pytest.raises(ValueError):
        Spectrum.fit(v, -1)
