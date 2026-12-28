import numpy as np
import torch

from src.nn.sc_fm.beta import mmd, secant_loss
from src.nn.sc_fm.joint import JointVelocity


def test_full_state():
    torch.manual_seed(17)
    a = torch.rand(20) + 0.2
    b = torch.rand(20) + 0.2
    m = JointVelocity(a, b, condition_dim=7)
    x = torch.randn(32, 20)
    y = torch.randn_like(x)
    c = torch.randn(32, 7)
    one = m.integrate(x, c, "one")
    torch.testing.assert_close(one, x * torch.sqrt(b / a), atol=1e-6, rtol=1e-5)
    z = m.integrate(x, c, "mid", 128)
    np.testing.assert_allclose(
        one.detach().numpy(), z.detach().numpy(), atol=0.00015, rtol=0.0001
    )
    t = x.new_full((len(x), 1), 0.125)
    loss = secant_loss(m, m, x, y, c, t, t) + mmd(
        one.reshape(8, 4, -1), y.reshape(8, 4, -1)
    )
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    assert torch.all(m.expand.weight.grad.abs().sum(-1) > 0)
