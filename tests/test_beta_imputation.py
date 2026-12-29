import numpy as np

from src.nn.pop_fm.beta.imputation import Readout


def test_affine_geometry_and_shapes(tmp_path):
    r = np.random.default_rng(10)
    g = 12
    m = r.uniform(0.1, 0.3, (50, g))
    p = 2 * m
    v = 0.7 * m
    z = np.hstack(
        [m, p, v, np.broadcast_to([8.0, 65.0], (50, 2)), r.normal(size=(50, 9))]
    )
    for k in [1, 2, 3]:
        f = Readout.fit(z, g, k)
        f.save(tmp_path / "f.npz")
        f = Readout.load(tmp_path / "f.npz")
        c = f.take(z)
        assert len(f.scale) == c.shape[1] == g * k + 11
        np.testing.assert_allclose(f.expand(c), z, atol=0.001)
        np.testing.assert_allclose(
            f.geometry(c.mean(0)), f.geometry(c).mean(0), rtol=1e-7
        )
        np.testing.assert_allclose(f.expand(c[0]), f.expand(c)[0])
