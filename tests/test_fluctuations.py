import numpy as np
import pytest

from src.nn.scp_fm.fluctuations import Block, integrate, matrices, paired


def test_solution_transports_full_covariance_and_matches_midpoint():
    rng = np.random.default_rng(204)
    x = rng.normal(size=(100, 7))
    t = rng.normal(size=(90, 7)) @ rng.normal(size=(7, 7)) * 0.4
    a, b = matrices(x, t, 0.75, 0.5)
    layer = Block.fit(x, t, "matrix75_0.5")
    exact = layer.at(np.eye(7), layer.ratio**0.5)
    np.testing.assert_allclose(exact.T @ a @ exact, b, atol=1.0e-10)
    z = x[0]
    np.testing.assert_allclose(layer.path(z)[-1], layer.apply(z))
    u = layer.path(z, 64)
    np.testing.assert_allclose(u[0], z, atol=1.0e-8)
    np.testing.assert_allclose(u, layer.path(z, 64, True), atol=0.0005)
    # A direct solve of the full matrix ODE agrees even when covariances do not commute.
    y = z.copy()
    for i in range(16):

        def op(s):
            return np.linalg.solve((1 - s) ** 2 * a + s * s * b, s * b - (1 - s) * a)

        h = y + y @ op(i / 16) / 32
        y = y + h @ op((i + 0.5) / 16) / 16
    np.testing.assert_allclose(y, layer.apply(z), atol=1.0e-10)


def test_pair_shift_and_orthogonal_components():
    rng = np.random.default_rng(19900)
    t = rng.normal(size=(2, 4, 12))
    d = paired(t)
    np.testing.assert_allclose(paired(t + rng.normal(size=(2, 1, 12))), d)
    a = d.reshape(-1, 12)
    layer = Block.fit(a, 2 * a, "scalar_1.0")
    np.testing.assert_allclose(layer.path(a[0], 64, True)[-1], 2 * a[0], atol=0.001)
    np.testing.assert_allclose(Block.fit(a, 2 * a, "translate").apply(a), a)
    with pytest.raises(ValueError):
        paired(t[:, :3])
    with pytest.raises(ValueError):
        integrate(np.array([-1.0]), 2)
