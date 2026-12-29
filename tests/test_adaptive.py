import numpy as np
from test_beta_projection import fixture

from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.sparse import frame
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive, recover, response_axes
from src.nn.scp_fm.population import Chart


def test_measured_directions_preserved(tmp_path):
    a, ref, z = fixture()
    g = len(ref.avg)
    b = BlockCodec.fit(ref, z[0], z, 16, 4, 128, 64, True)
    base = z[0, :g]
    ax = response_axes(b, base, z[:, :g], np.arange(len(z)), 4)
    for d in (0, 4):
        m = Adaptive.make(b, base, ax[:, :d], 0, 16, 24, 128, 64)
        m.save(tmp_path / "code.npz")
        m = Adaptive.load(tmp_path / "code.npz", ref)
        np.testing.assert_allclose(m.take(z)[0], m.encode(a[0]), atol=1e-5)
        np.testing.assert_allclose(
            m.take(z).mean(0), m.take(z.mean(0, dtype=float)), atol=1e-4
        )
        assert m.restore_mean(m.take(z)).shape == (len(z), g)
        delta = np.zeros((3, g))
        idx = np.array([2, 71, 130])
        delta[np.arange(3), idx] = 1
        np.testing.assert_allclose(
            m.combine(z[2, :g] + delta, z[2, 3 * g :] + np.zeros((3, 1)))
            - m.take(z[2]),
            Chart(m).directions(idx),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            m.restore_mean(m.take(z)[0]), m.restore_mean(m.take(z))[0], atol=1e-6
        )
    A = frame(16, 12301, 64)
    x = np.random.default_rng(123).normal(size=(7, 9, 64))
    x[..., :3] -= 24
    t = x @ A.T
    np.testing.assert_allclose(recover(t, A, np.full_like(x, 25)) @ A.T, t, atol=1e-6)
