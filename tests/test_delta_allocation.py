import numpy as np

from src.nn.pop_fm.delta import Allocation, canonical, encode, recover, stats


def test_roundtrip():
    rng = np.random.default_rng(33)
    for n in [1, 2, 11, 64, 127, 128]:
        a = rng.poisson(1, (n, 70)).astype("uint16")
        a[:, 0] = 0
        a[:, 1] = 65535
        a[:, -1] = rng.integers(0, 65536, n)
        if n > 2:
            a[0] = a[1, ::-1]
        z = encode(a)
        assert z.allocation == encode(a[::-1]).allocation
        np.testing.assert_array_equal(recover(z), canonical(a))
        template = Allocation(a)
        np.testing.assert_array_equal(template.transfer(z.z), a)
        b = rng.poisson(1.7, a.shape)
        np.testing.assert_allclose(stats(template.transfer(stats(b))), stats(b))


def test_delta_preserves_distinct_allocations_with_identical_summaries():
    from src.nn.pop_fm.delta import residual

    a = np.array([[1, 1], [2, 2]], dtype="u2")
    b = np.array([[1, 2], [2, 1]], dtype="u2")
    np.testing.assert_array_equal(stats(a), stats(b))
    assert encode(a).allocation != encode(b).allocation
    fixed = np.r_[[1., 1., 1., 1., 1., 1., 9., 81.], np.zeros(1224)]
    assert residual.encode(a, fixed) != residual.encode(b, fixed)
    for cells in (a, b):
        np.testing.assert_array_equal(recover(encode(cells)), canonical(cells))
        extra = residual.encode(cells, fixed)
        np.testing.assert_array_equal(residual.decode(extra, fixed), canonical(cells))
