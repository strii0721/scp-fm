import numpy as np
import torch

from src.nn.sc_fm.beta import secant_loss
from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.population_loss import kernel_mmd


def sample():
    torch.manual_seed(254)
    q = np.linalg.qr(np.random.default_rng(12).normal(size=(27, 5)))[0]
    net = IntervalBlocks(q, [5, 10, 4, 8], np.arange(1, 6), 16)
    x = torch.randn(12, 27)
    c = torch.randn(12, 5)
    return net, x, c


def test_composition(tmp_path):
    net, x, c = sample()
    t = torch.rand(len(x), 1)
    h = torch.zeros_like(t)
    torch.testing.assert_close(net(x, t, h, c), torch.zeros_like(x))
    torch.nn.init.normal_(net.mlp[-1].weight, std=0.055)
    torch.nn.init.normal_(net.gates[-1].weight, std=0.025)
    v = net(x, t, h, c)
    assert (v - net(x, t, 1 - t, c)).norm() > 0.001
    assert (v - net(x, t, h, c.flip(0))).norm() > 0.001
    torch.testing.assert_close(v, net(x, t, None, c))
    z = torch.zeros_like(t)
    torch.testing.assert_close(net.integrate(x, c, "one"), x + net(x, z, z + 1, c))
    torch.testing.assert_close(net.integrate(x, c, "tangent"), x + net(x, z, z, c))
    torch.testing.assert_close(
        net.integrate(x, c, "secant", 1), net.integrate(x, c, "one")
    )
    y = net.integrate(x, c, steps=16)
    net.save(tmp_path / "v.pt", np.ones(5))
    reload, s = IntervalBlocks.load(tmp_path / "v.pt")
    np.testing.assert_array_equal(s, np.ones(5))
    torch.testing.assert_close(y, reload.integrate(x, c, steps=16), rtol=0, atol=0)


def test_gradient_paths():
    m, x, c = sample()
    teacher, _, _ = sample()
    torch.nn.init.normal_(teacher.gates[-1].weight, std=0.05)
    y = torch.randn_like(x)
    h = torch.tensor([[0.5], [0.25], [0.125], [0.0625]]).repeat(3, 1)
    t = (1 - 2 * h) * torch.rand_like(h)
    loss = secant_loss(m, teacher, x, y, c, t, h)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert sum(p.grad.norm() for p in m.parameters()) > 0
    m.zero_grad(set_to_none=True)
    v = m.integrate(x, c, "one")
    value = kernel_mmd(
        v.view(3, 4, -1), y.view(3, 4, -1), torch.tensor([0.5, 1.0, 2.0])
    ).mean()
    value.backward()
    assert sum(p.grad.norm() for p in m.parameters()) > 0


def test_equal_budget():
    from src.nn.sc_fm.fit_interval import MODES, Schedule, fit

    cfg = Schedule(steps=4, groups=3, repeats=2, warm=1, ramp=(1, 3), monitor=2, log=2)
    initial = []
    for k in MODES:
        m, x, c = sample()

        def local(v):
            return v[:, :13].unsqueeze(2) * v[:, :13].unsqueeze(1)

        data = dict(
            source=x,
            target=torch.randn(12, 3, 27),
            move=torch.randn_like(x),
            c=c,
            sigma=torch.ones(3),
            local=local,
            norm=1.0,
        )
        result = fit(m, data, k, 1, cfg)
        calls = result["calls"]
        assert calls["instant"] == 4
        assert calls["teacher"] == 6 * k.startswith("sec")
        assert calls["predict"] == (
            0 if k in ("sec", "cfm") else 24 if k == "sec_mid" else 3
        )
        assert np.isfinite(result["trace"]).all()
        initial.append(result["trace"][0][1])
    np.testing.assert_allclose(initial, initial[0], atol=1e-6)
