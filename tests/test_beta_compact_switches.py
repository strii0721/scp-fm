import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.composition import Composition, groups
from src.nn.pop_fm.beta.compact.switches import adjust, assignments, matched


@pytest.mark.parametrize("key", list(groups))
def test_switches(key):
    rng = np.random.default_rng(201)
    x = rng.poisson(rng.uniform(0.1, 1.5, size=(117, 1)), size=(117, 523))
    log = lambda a: np.log1p(a[:, :522] * (10000.0 / a.sum(1)[:, None]))
    ref = log(x)
    c = Composition.fit(ref, ref.mean(0), groups[key])
    z = c.encode(ref)
    y = x.copy()
    for row in y.T:
        rng.shuffle(row)
    p = np.linalg.qr(rng.normal(size=(523, 12)))[0]
    result, trace = adjust(y, p, c, z, strength=10, sweeps=3, block=64)
    assert trace[-1] < trace[0]
    np.testing.assert_array_equal(np.sort(y, axis=0), np.sort(result, axis=0))
    np.testing.assert_array_equal(y.sum(1), result.sum(1))
    np.testing.assert_array_equal(y[:, 522], result[:, 522])
    a = c.values(log(y))
    q = assignments(a, c.quantiles(z, len(y)))
    diff = log(result) - log(y)
    loss = (diff @ p[:-1]) ** 2
    loss2 = ((c.values(log(result)) - q) / c.scale) ** 2
    np.testing.assert_allclose(loss.mean() + 10 * loss2.mean(), trace[-1], atol=1.0e-9)
    np.testing.assert_array_equal(adjust(y, p, c, z, strength=0)[0], y)


def test_pairs():
    a = np.array([[1, -2, -1, 1, -1, 0, 8, -8], [-1, 1, 0, -2, -3, 4, -4, -5]])
    cost = np.ones_like(a, dtype=float)
    cost[0, 3] = -40
    cost[0, 4] = -4
    cost[0, 6] = -1
    cost[1, 6] = -2
    i, u, v = matched(cost, a)
    np.testing.assert_array_equal(a[i, u], -a[i, v])
    assert list(zip(i, u, v)) == [(0, 3, 4), (1, 5, 6)]
