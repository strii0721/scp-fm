import numpy as np
import torch

from src.nn.pop_fm.shared.interval_code import Marginal, fit_tables, select


def test_interval_encoding():
    x = np.random.default_rng(34).random((101, 17), dtype=np.float32)
    x[x < 0.31] = 0
    x[:, 0] = 0
    x[:, 1] = 0.1
    for k, a in fit_tables(x, [1, 2, 4], 32).items():
        b = Marginal.load(a, "cpu")
        z = torch.tensor(x)
        p = b.encode(z)
        assert p.shape == (17, k, 2)
        torch.testing.assert_close(p, b.encode(z.flip(0)))
        mass, mean = b.components(p)
        torch.testing.assert_close((mass * mean).sum(1), z.mean(0))
        torch.testing.assert_close(1 - mass.sum(1), (z == 0).float().mean(0))
        assert (b.templates > 0).all()
        torch.testing.assert_close(b.templates.mean(-1), torch.ones_like(mass))
        u = (torch.arange(32 * 101) + 0.5) / (32 * 101)
        draws = b.draw(p, u[:, None].expand(-1, 17))
        torch.testing.assert_close(draws.mean(0), z.mean(0))
        assert (draws[:, 0] == 0).all()
        assert (draws >= 0).all()
        assert b.energy(z) >= 0


def test_validation_energy_exact():
    x = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 3.0], [2.0, 5.0]], np.float32)
    z = torch.tensor(x)
    b = Marginal.load(fit_tables(x, [1], 8)[1], "cpu")
    d = b.draw(b.encode(z), ((torch.arange(32) + 0.5) / 32)[:, None].expand(-1, 2))

    def diff(a, b):
        return (a[:, None] - b[None]).abs().mean()

    torch.testing.assert_close(
        torch.tensor(b.energy(z)), 2 * diff(z, d) - diff(d, d) - diff(z, z)
    )
    assert select({1: [10.0, 10.0], 2: [1.08, 1.08], 4: [0.9, 1.1]}) == 2
