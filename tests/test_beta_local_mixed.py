import numpy as np

from src.nn.pop_fm.beta.local import centered
from src.nn.pop_fm.beta.local.mixed import DepthLocal, attenuate


def test_mixed_shape():
    rng = np.random.default_rng(131)
    h = rng.normal(size=(400, 8))
    s = DepthLocal.fit(h, h - h.mean(0))
    x = h[:128].copy()
    for fixed in (False, True):
        if fixed:
            x[:, 0] = 1.0
        a, c = centered(x)
        y = s.vector(x)
        block = (s.vector(x[63:]) * 65 + s.vector(x[:63]) * 63) / 128
        np.testing.assert_allclose(y, block, atol=1e-7)
        ref = s.reference_at(a, c, "mixed")
        z = s.solve(h[128:256], a, c, attenuate(y, ref, 0.65, 1.0))
        np.testing.assert_allclose(z.mean(0), a, atol=1e-9)
        np.testing.assert_allclose(centered(z)[1], c, atol=1e-9)
        assert y.shape == (256,)
