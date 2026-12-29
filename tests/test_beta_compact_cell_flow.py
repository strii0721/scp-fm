import pytest
import torch

from src.nn.pop_fm.beta.compact.cell_flow import MODES, CellFlow


@pytest.mark.parametrize("mode", MODES)
def test_flow(mode, tmp_path):
    m = CellFlow(
        mode,
        torch.zeros(50),
        torch.ones(50),
        torch.zeros(742),
        torch.ones(742),
        torch.eye(50),
        24,
    )
    torch.manual_seed(244)
    x = torch.randn(2, 16, 50)
    h = torch.randn(2, 742)
    center = torch.randn(2, 50)
    scale = torch.rand(2, 50) + 0.5
    z = m.sample(x, h, center, scale, 32)
    torch.testing.assert_close(m.standardize(z, center, scale), x, rtol=1e-4, atol=2e-5)
    torch.nn.init.normal_(m.out[-1].weight, std=0.05)
    a = m.sample(x, h, center, scale)
    b = m.sample(x[:1, :5], h[:1], center[:1], scale[:1])
    torch.testing.assert_close(a[:1, :5], b)
    m.save(tmp_path / "model.pt")
    r = CellFlow.load(tmp_path / "model.pt")
    torch.testing.assert_close(a, r.sample(x, h, center, scale))
    v = m.sample(x, h.flip(0), center, scale)
    if mode == "unconditional":
        torch.testing.assert_close(v, a)
    else:
        assert (v - a).norm() > 0.01
