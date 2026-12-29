import numpy as np

from src.cli.pop_fm.exp_270 import GammaControl, decode_gamma


def test_gamma_uses_only_flat_message():
    rng = np.random.default_rng(70)
    x = rng.poisson(1, (128, 75)).astype("f")
    g = GammaControl(75)
    z = g.geo.flat(g.geo.encode(x))
    support, p, _ = decode_gamma(g.geo, z.copy())
    assert z.size > x.size and z.ndim == 1
    assert len(support) == len(p) == 128
    y, _ = g(x, [0, 1])["gamma"]
    assert y.shape == (2, *x.shape)
    np.testing.assert_array_equal(
        y[0], support[np.random.default_rng(0).choice(128, 128, p=p)]
    )
    assert not np.array_equal(y[0], y[1])
