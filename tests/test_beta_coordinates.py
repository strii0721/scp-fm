import numpy as np
import pytest
from test_beta_projection import fixture

from src.nn.pop_fm.beta.coordinates import StateChart, mass, probabilities, sphere
from src.nn.pop_fm.beta.completion import covariance
from src.nn.pop_fm.beta.sparse.covariance import Cross


def test_spherical_histograms():
    x = (
        np.random.default_rng(0)
        .multinomial(8, np.ones(33) / 33, size=(9, 8))[..., :-1]
        .reshape(9, -1)
        / 8
    )
    np.testing.assert_allclose(mass(sphere(x)), x, atol=1e-9)
    np.testing.assert_allclose(mass(sphere(x[0])), x[0], atol=1e-9)
    for a in [1e-4, -0.5, 1.0, 8.0, 1e200]:
        p = probabilities(mass(sphere(x) * a))
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)
        assert p.min() >= 0
    with pytest.raises(ValueError):
        sphere(np.ones(32))


def test_chart_and_extrapolation():
    _, ref, z = fixture()
    u = ref.take(z).astype(float)
    j = ref.depth_index
    C = covariance(u, u[..., j - 4 : j], j, ref.basis.log_depth)
    h = Cross.fit(2, "ordered", C, C, ref.basis.log_depth)
    rng = np.random.default_rng(12)
    x = np.column_stack(
        (
            h.take(u),
            rng.multinomial(8, np.ones(33) / 33, size=(len(u), 8))[..., :-1].reshape(
                len(u), -1
            )
            / 8,
        )
    )
    for root in [True, False]:
        m = StateChart(h, j - 4, j, x.shape[-1], root)
        q = m.transform(x)
        np.testing.assert_allclose(m.restore(q), x, atol=1e-8)
        v = m.restore(1.1 * q - 0.1 * q[::-1])
        assert np.linalg.eigvalsh(h.matrix(v[:, : m.main])).min() > -1e-9
        for method in ["fixed", "equal", "reliable"]:
            scale, w = m.calibrate(q, q.reshape(8, 3, -1), method)
            np.testing.assert_allclose(
                np.var(q * scale, axis=0).sum(), sum(w), atol=1e-9
            )
            assert np.all(scale > 0)
    m = StateChart(h, j - 4, j, x.shape[-1], True)
    # A point mass has a singular covariance, including zero conditional variance.
    a = x[0].copy()
    _, raw = h.block(a[: m.main])
    a[j + 1 : m.main] = raw
    a[j + 1] = a[j] ** 2
    np.testing.assert_allclose(m.restore(m.transform(a)), a, atol=1e-7)
