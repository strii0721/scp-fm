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


def test_accept_same_training_source():
    from src.cli.pop_fm.exp_270 import same_training_source

    assert same_training_source("fe5d0ec6f28ff06adbd3b985bd5f1b2a14cb9fea")
    assert same_training_source("f9c6b793274bbe11e0aa52498053b34ded4de8c5")
    assert not same_training_source("bc0ad5c0f3ee9f0e0eab9904b70443644a7548cf")
    assert not same_training_source("fe5d0ec")
