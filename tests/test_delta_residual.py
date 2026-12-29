import numpy as np
import pytest

from src.nn.pop_fm.delta import canonical
from src.nn.pop_fm.delta.residual import Innovation, decode, encode, estimate


@pytest.mark.parametrize("n,g", [(1, 1), (5, 3), (33, 177), (128, 400)])
def test_integer_innovation(n, g):
    rng = np.random.default_rng(193)
    c = rng.poisson(0.8, (n, g)).astype("u2")
    c[:, 0] = 0
    c[-1, 0] = 65535
    if g > 3:
        c[:2, 2] = 30001
    m = rng.uniform(0, 0.6, size=g)
    z = np.r_[m, 0.5 + m / 2, m * 1.2, 9.0, 81.23, np.zeros(1224)]
    code = encode(c, z)
    copy = Innovation.parse(code.serialize())
    assert (
        code == copy
        and len(code.serialize()) == code.nbytes
        and code == encode(c[::-1], z)
    )
    np.testing.assert_array_equal(canonical(c), decode(copy, z))
    z1 = z.copy()
    z1[:g] *= 1.8
    a, b = estimate(z, n, g), estimate(z1, n, g)
    p = decode(code, z1)
    assert (p >= 0).all()
    term = (c.sum(0, dtype="i8") + b[0] - a[0]).clip(0, n * 65535)
    np.testing.assert_array_equal(p.sum(0), term)


def test_all_zero_and_outside():
    c = np.array([[0, 0, 0, 7], [0, 0, 0, 10], [0, 0, 0, 2]], dtype=np.uint16)
    z = np.r_[np.zeros(9), 2.0, 4.1, np.zeros(1224)]
    code = encode(c, z, True)
    np.testing.assert_array_equal(canonical(c), decode(code, z, True))
