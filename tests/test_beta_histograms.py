import numpy as np

from src.nn.pop_fm.beta.histograms import histogram, probabilities, quantile_map


def test_shapes_and_symmetry():
    grid = np.linspace(-4, 4, 33)
    a = np.repeat([[-1, 2], [1, 3]], 64, axis=0)
    b = np.repeat([[-2, 1], [0, 2], [2, 3]], [16, 96, 16], axis=0)
    z = histogram(a, grid)
    v = histogram(b, grid)
    np.testing.assert_allclose((z + v) / 2, histogram(np.concatenate([a, b]), grid))
    np.testing.assert_allclose(z, histogram(a[::-1], grid))
    p = probabilities(v, len(grid))
    assert np.allclose(p.sum(1), 1)
    h = np.random.default_rng(7).normal(size=(128, 2))
    np.testing.assert_allclose(np.sort(quantile_map(h, p, grid)[:, 0]), b[:, 0])
    assert not np.allclose(z, v)
