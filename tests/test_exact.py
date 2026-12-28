import numpy as np
import pytest

from src.nn.sc_fm.exact import Exact, slope


def example():
    rng = np.random.default_rng(14704)
    a = rng.normal(size=(4, 4))
    b = rng.normal(size=(4, 4))
    q = np.linalg.qr(rng.normal(size=(60, 4)))[0]
    a = a.T @ a + np.eye(4)
    b = b.T @ b + 2 * np.eye(4)
    return Exact.build(q, a, b, 0.07, 0.21), a, b, rng.normal(size=(16, 60))


def test_semigroup_and_covariance():
    ex, a, b, x = example()
    drift = x[::-1].copy()
    op, tail = ex.linear(0, 1)
    m = op + np.eye(4)
    np.testing.assert_allclose(m.T @ a @ m, b, atol=1e-10)
    assert abs(1 + tail - np.sqrt(3)) < 1e-10
    y = x
    for i in range(8):
        y = ex.step(y, i / 8, 1 / 8, drift)
    np.testing.assert_allclose(y, ex.step(x, 0, 1, drift), atol=1e-10)
    np.testing.assert_allclose(
        slope(0.3, 1e-14, ex.ratio), slope(0.3, 0, ex.ratio), atol=1e-10
    )
    for t, h in [(0, -0.1), (-0.1, 0.2), (0.51, 0.5)]:
        with pytest.raises(ValueError):
            ex.linear(t, h)


def test_noncommuting_instantaneous_velocity():
    ex, a, b, x = example()
    t = 0.41
    m, tail = ex.linear(t, 0)
    np.testing.assert_allclose(
        ((1 - t) ** 2 * a + t**2 * b) @ m, t * b - (1 - t) * a, atol=1e-10
    )
    np.testing.assert_allclose(ex.velocity(x, 0, 0, x), np.zeros_like(x), atol=1e-10)


def test_neural_initializer_and_gradient(tmp_path):
    torch = pytest.importorskip("torch")
    from src.nn.sc_fm.structured import Structured

    ex, a, b, x = example()
    net = Structured(ex, [12, 5, 43])
    z = torch.tensor(x, dtype=torch.float32)
    c = z[:, :4]
    for t, h in [(0.0, 0.0), (0.5, 0.25), (0.0, 1.0), (0.8, 0.0)]:
        u = net(z, torch.full((len(z), 1), t), torch.full((len(z), 1), h), c)
        np.testing.assert_allclose(
            u.detach().numpy(), ex.velocity(x, t, h, np.zeros_like(x)), atol=2e-6
        )
    v = net.integrate(z, c, "one")
    torch.testing.assert_close(
        v, net.integrate(z, c, "secant", 8), atol=4e-6, rtol=1e-5
    )
    torch.testing.assert_close(v, net.integrate(z, c, "mid", 128), atol=2e-4, rtol=1e-4)
    v.square().mean().backward()
    assert net.mlp[-1].weight.grad.abs().min() > 0
    net.save(tmp_path / "test.pt", np.ones(4))
    other, scale = Structured.load(tmp_path / "test.pt")
    torch.testing.assert_close(other.integrate(z, c, "one"), v)
    np.testing.assert_array_equal(scale, np.ones(4))
