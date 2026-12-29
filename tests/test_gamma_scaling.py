import numpy as np
import pytest

from src.nn.pop_fm.gamma.geometry import GeometricMoments
from src.nn.pop_fm.gamma.geometry.scaling import FieldScaler


def test_field_scale():
    rng = np.random.default_rng(12)
    m = GeometricMoments(100)
    s = FieldScaler.fit(m, rng.random((3, 40, 100)))
    assert len(s.scales) == 8 + len(m.weights)
    z = np.array([m.flat(m.encode(x)) for x in rng.random((2, 40, 100))])
    u = s.transform(z)
    np.testing.assert_allclose(s.transform(u, inverse=True), z, rtol=1e-6)
    np.testing.assert_allclose(s.distance(*u), np.linalg.norm(z[0] - z[1]), rtol=1e-6)
    np.testing.assert_allclose(s.transform(z.mean(0)), u.mean(0), atol=2e-6)
    with pytest.raises(ValueError):
        FieldScaler.fit(m, [])
