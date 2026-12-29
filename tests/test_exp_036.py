import numpy as np
import torch

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.beta.grouped.gaussian_population import GaussianPopulation
from src.nn.pop_fm.shared.interval_code import fit_tables


def test_packed_moments_condition_and_absences():
    x = np.random.default_rng(12).uniform(0.0, 1.0, (42, 13)).astype(np.float32)
    x[:, 0] = 0
    cfg = {"evaluation": {"seed": 412}}
    basis = {**fit_tables(x, [2], 16)[2], **pc_basis(x, [x], 21, "cpu")}
    for arm in ("adaptive", "static", "independent"):
        net = GaussianPopulation(cfg, basis, arm, "cpu")
        a = torch.tensor(x[:12])
        code = net.encode(a)
        if arm == "adaptive":
            assert code[1].numel() == 21
            torch.testing.assert_close(code[1], net.encode(a.flip(0))[1])
            target = torch.cov((a @ net.v).T, correction=0)
            factor = net.loadings(code[1])
            torch.testing.assert_close(
                factor @ factor.T, net.v @ target @ net.v.T, atol=3.0e-6, rtol=1.0e-4
            )
        assert net.encode(a[:1])[0].shape == code[0].shape
        y = net.decode(code, 83, 13, 0, 1)
        assert (
            y.shape == (83, 13)
            and torch.count_nonzero(y[:, 0]) == 0
            and torch.isfinite(y).all()
        )
        assert torch.equal(y, net.decode(code, 83, 13, 0, 1))
