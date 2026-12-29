import numpy as np
import torch

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.beta.grouped.full_groups import Model
from src.nn.pop_fm.shared.interval_code import fit_tables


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
