import numpy as np
import pytest

from src.evaluation.pop_fm.parity import directions, make_pair, pairs, values


def test_integer_coupling():
    r = np.random.default_rng(184)
    a = r.poisson(3, size=(13, 80))
    b = np.linalg.qr(r.normal(size=(80, 43)))[0]
    for k in ("first", "middle", "late", "orthogonal"):
        d = directions(b, k, 17)
        if k == "orthogonal":
            np.testing.assert_allclose(b.T @ d, 0, atol=1e-12)
        p = pairs(a.mean(0), d, 44, 10)
        x, y = make_pair(a, p)
        np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(y, axis=0))
        np.testing.assert_array_equal(
            np.sort(x, axis=1), np.repeat(np.sort(a, axis=1), 4, axis=0)
        )
        np.testing.assert_array_equal(y.sum(1), x.sum(1))
        u, v = [np.log1p(w * (10000 / w.sum(1))[:, None]) for w in (x, y)]
        np.testing.assert_allclose(u.T @ u, v.T @ v, atol=1e-12)
        for i, j in p[:, 0]:
            np.testing.assert_array_equal(
                np.unique(x[:, [i, j]], axis=0, return_counts=True)[1],
                np.unique(y[:, [i, j]], axis=0, return_counts=True)[1],
            )
        pts = np.stack([u @ d, v @ d])
        delta = values(pts, pts[0].mean(0), pts[0].std(0))
        assert not np.allclose(delta[0], delta[1])
    with pytest.raises(ValueError):
        make_pair(a, p * 0)
