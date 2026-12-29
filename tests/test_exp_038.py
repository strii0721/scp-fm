import numpy as np
import torch

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.beta.grouped.gaussian_population import GaussianPopulation
from src.nn.pop_fm.beta.grouped.stratified_population import create, stratify
from src.nn.pop_fm.shared.interval_code import fit_tables


def test_stratified_samples():
    x = np.random.default_rng(77).uniform(0.0, 1.0, (60, 11)).astype("f4")
    x[x < 0.6] = 0
    x[:, 0] = 0
    cfg = {"evaluation": {"seed": 112}}
    basis = {**fit_tables(x, [2], 16)[2], **pc_basis(x, [x], 21, "cpu")}
    base = GaussianPopulation(cfg, basis, "adaptive", "cpu")
    code = base.encode(torch.tensor(x[:21]))
    for name in (
        "linear",
        "adjusted",
        "adaptive",
        "latin_linear",
        "latin_adjusted",
        "latin_raw",
    ):
        net = create(cfg, basis, name, None, "cpu")
        y = net.decode(code, 1024, 1, 0, 0)
        assert y.shape == (1024, 11) and (y >= 0).all() and torch.isfinite(y).all()
        assert (y[:, 0] == 0).all()
        if name.startswith("latin_"):
            count = (y > 0).sum(0)
            expected = code[0][:, :, 0].sum(1) * len(y)
            assert ((count - expected).abs() <= 1).all()
        if name == "adaptive":
            torch.testing.assert_close(base.decode(code, 1024, 1, 0, 0), y)
        torch.testing.assert_close(
            net.scores(code, 16384, 1, 0, 0).std(dim=0),
            torch.ones(11),
            rtol=0.0,
            atol=0.04,
        )


def test_rank_strata():
    z = torch.tensor([[5.0, 1.0], [2.0, 7.0], [0.0, 4.0]])
    u = stratify(z, torch.full_like(z, 0.5))
    torch.testing.assert_close(
        u, (torch.tensor([[2.0, 0.0], [1.0, 2.0], [0.0, 1.0]]) + 0.5) / 3
    )
