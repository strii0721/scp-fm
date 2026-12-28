import numpy as np
import pytest
import torch

from src.nn.sc_fm.block_velocity import BlockVelocity, instant, load_velocity


def example():
    r = np.random.default_rng(765)
    q = np.linalg.qr(r.normal(size=(13, 3)))[0]
    return BlockVelocity(q, (2, 4, 7), np.ones(3))


def test_integration_and_grads(tmp_path):
    a = example()
    x = torch.randn(17, 13)
    c = torch.randn(17, 3)
    t = torch.rand(17, 1)
    assert torch.equal(a.integrate(x, c, steps=3), x)
    with torch.no_grad():
        a.gates[-1].bias.fill_(0.2)
    # All 13 dimensions must be transported including those outside span(q).
    torch.testing.assert_close(
        a.integrate(x, c, steps=32), x * np.exp(0.2), rtol=1e-5, atol=1e-6
    )
    opt = torch.optim.AdamW(a.parameters(), lr=0.01)
    for _ in range(4):
        opt.zero_grad()
        (instant(a, x, t, c) - x).square().mean().backward()
        opt.step()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        for p in a.parameters()
    )
    path = tmp_path / "a.pt"
    a.save(path, np.ones(3))
    other, s = load_velocity("estimated", path)
    np.testing.assert_array_equal(s, np.ones(3))
    torch.testing.assert_close(
        a.integrate(x, c, steps=7), other.integrate(x, c, steps=7)
    )
    assert not torch.allclose(instant(a, x, t, c), instant(a, x, t, -c))
    with pytest.raises(ValueError):
        a(x, t, torch.ones_like(t), c)
    with pytest.raises(ValueError):
        a.integrate(x, c, steps=0)


def test_block_partition():
    with pytest.raises(ValueError):
        BlockVelocity(np.eye(5), [2, 2], np.ones(5))
