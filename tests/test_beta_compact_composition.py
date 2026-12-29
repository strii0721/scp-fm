import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.composition import Composition, groups
from src.nn.pop_fm.beta.coordinates import mass, sphere


@pytest.mark.parametrize("choice", list(groups.values()))
def test_compose(choice, tmp_path):
    rng = np.random.default_rng(16)
    x = np.log1p(rng.poisson(0.2, (64, 203)).astype(float))
    m = Composition.fit(x, x.mean(0), choice)
    z = m.encode(x)
    assert m.width == 128
    np.testing.assert_allclose(z, m.encode(x[::-1]), atol=1e-7)
    np.testing.assert_allclose(z, m.encode(np.tile(x, (2, 1))), atol=1e-7)
    np.testing.assert_allclose(
        z, (m.encode(x[:16]) + 3 * m.encode(x[16:])) * 0.25, atol=1e-7
    )
    np.testing.assert_allclose(mass(sphere(z)), z, atol=1e-7)
    q = m.quantiles(z, 64)
    assert np.all(np.diff(q, axis=0) >= 0)
    assert (
        np.max(np.mean(abs(q - np.sort(m.values(x), axis=0)), axis=0) / m.scale) < 0.19
    )
    m.save(tmp_path / "m.npz")
    np.testing.assert_array_equal(Composition.load(tmp_path / "m.npz").encode(x), z)
    with pytest.raises(ValueError):
        m.encode(x[:, 1:])
    with pytest.raises(ValueError):
        m.quantiles(z, -1)
    with pytest.raises(ValueError):
        m.quantiles(z / 0.1, 64)
