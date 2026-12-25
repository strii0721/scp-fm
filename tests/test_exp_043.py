import numpy as np
import torch

from src.cli.fit_interval import pc_basis
from src.nn.interval_code import fit_tables
from src.nn.population_sampler import GroupSampler
from src.nn.reduced_population import experts, fit, rank_for_budget


def test_group_budget_and_separate_training_templates(tmp_path):
    assert rank_for_budget(4356, 182, 4, 4) == 90
    x = np.random.default_rng(235).random((120, 23), dtype="f4")
    x[x < 0.5] = 0
    cfg = {
        "evaluation": {"seed": 33},
        "method": {"groups": 4},
        "encoding": {"resolution": 8},
    }
    basis = {**fit_tables(x, [4], 8)[4], **pc_basis(x, [x], 210, "cpu")}
    info = {
        "extra": fit(cfg, basis, x, np.arange(len(x)), np.arange(len(x)) % 4, tmp_path)
    }
    for name in ("reduced_iid", "reduced_stratified"):
        ms, mode = experts(cfg, basis, info, name, "cpu", tmp_path)
        g = GroupSampler(cfg, basis, [0.95, 1.4, 2.1], ms, "cpu", mode)
        assert g.info["size"] <= 4 * 2 * 23 + 210
        y = g.decode(g.encode(torch.tensor(x)), 130, 17)
        assert y.shape == (130, 23) and torch.isfinite(y).all()
        assert (y >= 0).all()
