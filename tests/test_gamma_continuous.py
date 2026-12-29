import numpy as np
import pytest

from src.nn.pop_fm.gamma.continuous import ContinuousMoments


def test_repeat_additive_and_decoding():
    rng = np.random.default_rng(44)
    x = rng.uniform(0.01, 2, (16, 80)).astype("f")
    x[x < 1] = 0
    m = ContinuousMoments(80, 24)
    a = m.encode(x)
    b = m.encode(x[::-1])
    np.testing.assert_allclose(a.flat(), b.flat(), atol=1e-7)
    np.testing.assert_allclose(m.encode(np.repeat(x, 2, 0)).flat(), a.flat(), atol=1e-7)
    np.testing.assert_allclose(
        a.flat(),
        0.25 * m.encode(x[:4]).flat() + 0.75 * m.encode(x[4:]).flat(),
        atol=2e-7,
    )
    y, p, d = m.recover(m.encode(np.vstack([x, x[:1]])))
    assert d["rank"] == 16
    np.testing.assert_allclose(sorted(p), [1 / 17] * 15 + [2 / 17], atol=1e-8)
    np.testing.assert_allclose(y, x[np.argsort(x @ m.omega[:, 0])], atol=1e-5)
    assert m.sample(a, 19, rng).shape == (19, 80)
    with pytest.raises(ValueError):
        ContinuousMoments(80, 10).recover(ContinuousMoments(80, 10).encode(x))


def test_single():
    m = ContinuousMoments(5, 10)
    np.testing.assert_array_equal(
        m.sample(m.encode(np.zeros((1, 5))), 9, np.random.default_rng()),
        np.zeros((9, 5)),
    )
