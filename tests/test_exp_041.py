import numpy as np
import torch

from src.cli.fit_interval import pc_basis
from src.nn.compact_groups import Model, mixture_cdf
from src.nn.interval_code import fit_tables


def test_weighted_codes_and_empty_groups():
    rng = np.random.default_rng(47)
    x = rng.random((52, 17), dtype="f4")
    x[x < 0.45] = 0
    x[:, 0] = 0
    basis = {**fit_tables(x, [2], 16)[2], **pc_basis(x, [x], 21, "cpu")}
    cfg = {"evaluation": {"seed": 234}}
    m = Model(cfg, basis, [0.0, 1.0, 100.0], "cpu")
    x = torch.tensor(x)
    c = m.encode(x)
    a = m.encode(x[:12])
    b = m.encode(x[12:])
    for full, left, right in zip(c, a, b, strict=True):
        torch.testing.assert_close(
            full, (12 * left + 40 * right) / 52, atol=1e-6, rtol=1e-4
        )
    assert sum(v.numel() for v in c) == m.info["size"]
    y = m.decode(c, 8000, 17, 1, 2)
    assert torch.isfinite(y).all() and (y >= 0).all() and (y[:, 0] == 0).all()
    torch.testing.assert_close(x.mean(0), y.mean(0), rtol=0.0, atol=0.025)
    single = m.decode(m.encode(x[:1]), 20, 89, 2, 3)
    assert torch.isfinite(single).all()


def test_point_mass_interval():
    z = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    p = torch.tensor([0.25, 0.75])
    out = mixture_cdf(
        z,
        p,
        torch.tensor([[0.0, 0.0], [2.0, 1.0]]),
        torch.zeros_like(z),
        torch.full_like(z, 0.5),
    )
    torch.testing.assert_close(out, torch.tensor([[0.125, 0.625], [0.625, 0.125]]))
