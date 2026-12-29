import numpy as np
from test_beta_projection import fixture

from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.completion import Reduced


def test_partial_covariance(tmp_path):
    x, ref, z = fixture()
    b = BlockCodec.fit(ref, z[0], z, 32, 4, 128, 64, True)
    initial = b.encode(x[0])
    S = b.basis.moments(b.basis.encode(pad(x[0])))[1]
    for k in [0, 1, 2, 4]:
        m = Reduced.fit(b, k, S)
        m.save(tmp_path / "k.npz")
        m = Reduced.load(tmp_path / "k.npz", b)
        a = m.encode(x[0])
        assert len(a) == m.width
        np.testing.assert_allclose(m.restore(a), S, atol=2e-5)
        val = m.encode(x[5])
        restored = m.restore(val)
        np.testing.assert_allclose(
            restored[np.ix_(m.keep, m.keep)], m.block(val), atol=1e-7
        )
        assert np.linalg.eigvalsh(restored).min() > 0
        if k == 4:
            np.testing.assert_allclose(a, initial)
        full = m.lift(val)
        np.testing.assert_allclose(b.basis.moments(full)[1], restored, atol=2e-7)
        np.testing.assert_allclose(
            (a + val) / 2, m.encode(np.vstack([x[0], x[5]])), atol=1e-5
        )
