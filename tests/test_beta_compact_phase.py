import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.phase import convert, modes, moments
from src.nn.pop_fm.beta.compact.spectral import Spectrum


@pytest.mark.parametrize("mode", modes)
@pytest.mark.parametrize("residual", [True, False])
def test_phase_coordinates(mode, residual):
    r = np.random.default_rng(188)
    op = Spectrum.fit(r.normal(size=(120, 48)), 256, residual=residual)
    y = r.normal(size=(128, 48))
    x = np.stack([y, y + r.normal(size=48), y + 4 * r.normal(size=48)])
    a = np.stack([op.encode(z) for z in x])
    mu, v = moments(op, x.mean(1), np.array([np.cov(k.T, ddof=0) for k in x]))
    u = convert(op, a, mu, v, mode)
    np.testing.assert_allclose(convert(op, u, mu, v, mode, True), a, atol=2.0e-12)
    if mode in ("phase", "both"):
        np.testing.assert_allclose(u[1:], np.repeat(u[:1], 2, axis=0), atol=2.0e-12)
    if mode in ("gaussian", "both"):
        w, b, c, p, q = op.coefficients
        e = np.exp(-0.5 * v)
        g = np.concatenate(
            [
                (e * np.sin(mu) - mu * c) / p,
                (e * np.cos(mu) - b + 0.5 * c * (mu**2 + v - w)) / q,
            ],
            -1,
        )
        np.testing.assert_allclose(convert(op, g, mu, v, mode), 0, atol=2.0e-12)
    with pytest.raises(ValueError):
        convert(op, a, mu, -v, mode)
    with pytest.raises(ValueError):
        convert(op, a, mu, v, "bad")
