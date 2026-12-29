import numpy as np
import pytest

from src.nn.pop_fm.beta.cross_moments import canonical_groups, exchange
from src.nn.pop_fm.beta.full_panel import match_moves
from src.nn.pop_fm.beta.compact.neighborhood import Policy


def test_canonical():
    a = np.arange(65)
    b = a.copy()
    b[5], b[6] = b[6], b[5]
    np.testing.assert_array_equal(canonical_groups(a, 8), canonical_groups(b, 8))
    with pytest.raises(ValueError):
        canonical_groups(a, 3)
    with pytest.raises(ValueError):
        Policy(group=3)


def test_isolated_corrector():
    r = np.random.default_rng(2070)
    n, g = 64, 90
    x = r.poisson(2, (n, g))
    pad = np.c_[x, np.zeros(n, int)]
    axes = r.normal(size=(g, 8)) * 0.01
    e = r.normal(size=(n, 8))

    def decode(a):
        count, path = exchange(
            pad, axes, a, 3, 4, True, balance=match_moves, group_size=8
        )
        np.testing.assert_array_equal(count.sum(1), pad.sum(1))
        np.testing.assert_array_equal(np.sort(count, 0), np.sort(pad, 0))
        assert np.all(np.diff(path) <= 1e-10)
        return count

    y = decode(e)
    order = canonical_groups(x.sum(1), 8)
    e[order[0]] *= 2
    np.testing.assert_array_equal(y[order[8:]], decode(e)[order[8:]])
