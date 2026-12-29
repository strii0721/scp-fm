import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import Decoder, conserve, match_moves, pad


def test_exact_moves_and_quotas():
    rng = np.random.default_rng(9701)
    d = rng.integers(-15, 16, (73, 374))
    cost = rng.normal(size=d.shape)
    ok = match_moves(cost, d, cost < 0)
    assert np.all(cost[ok] < 0) and ok.sum() > 0
    assert np.all(np.sum(d * ok, axis=1) == 0)
    counts = rng.poisson(3, (11, 500))
    depth = rng.integers(123, 6000, 11)
    y = conserve(counts, depth)
    assert (y >= 0).all()
    assert np.array_equal(y.sum(1), depth)


def test_no_outside_counts():
    rng = np.random.default_rng(9702)
    x = rng.poisson(1.8, (128, 914)).astype(np.uint16)
    y = rng.poisson(2.2, (128, 914)).astype(np.uint16)
    b = Basis(
        expression(pad(x)).mean(0),
        np.linalg.qr(rng.normal(size=(914, 16)))[0].astype("f"),
        7.5,
    )
    z = b.encode(pad(x))
    decoder = Decoder(b, y)
    a = decoder.marginal(z)
    h, err = decoder.shape(a, z, return_path=True)
    assert np.array_equal(a.sum(1), h.sum(1)) and np.array_equal(
        np.sort(a, 0), np.sort(h, 0)
    )
    assert err[-1] < err[0]
    assert (h >= 0).all() and h.shape == x.shape
