import numpy as np
import torch

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.beta.grouped.full_groups import Model
from src.nn.pop_fm.beta.grouped.population_sampler import GroupSampler, full_experts
from src.nn.pop_fm.shared.interval_code import fit_tables
from src.nn.pop_fm.shared.sampling import systematic


def test_randomized_allocation():
    p = np.array([0.05, 0.3, 0.0, 0.65])
    for size in [1, 12, 20, 567]:
        v = systematic(p, size, np.random.default_rng(142))
        counts = np.bincount(v, minlength=len(p))
        assert len(v) == size and counts[2] == 0 and np.all(abs(counts - p * size) < 1)


def test_reproducible_conditional_generation():
    x = np.random.default_rng(303).random((51, 16), dtype=np.float32)
    x[x < 0.6] = 0
    cfg = {"evaluation": {"seed": 12121}}
    basis = {**fit_tables(x, [2], 8)[2], **pc_basis(x, [x], 21, "cpu")}
    cuts = [0.7, 1.1, 1.6]
    x = torch.tensor(x)
    original = Model(cfg, basis, cuts, "cpu")
    for strat in (True, False):
        gen = GroupSampler(
            cfg, basis, cuts, full_experts(cfg, basis, 4, "cpu"), "cpu", strat
        )
        code = gen.encode(x)
        torch.testing.assert_close(original.encode(x), code)
        assert gen.info["size"] == sum(c.numel() for c in code)
        y = gen.decode(code, len(x), 17)
        assert (y >= 0).all()
        if strat:
            torch.testing.assert_close((x > 0).sum(0), (y > 0).sum(0))
        else:
            torch.testing.assert_close(y, original.decode(code, len(x), 17, 0, 0))
        assert gen.decode(code, 800, 1).shape == (800, 16)
        assert gen.decode(gen.encode(x[:1]), 1, 3).shape == (1, 16)
