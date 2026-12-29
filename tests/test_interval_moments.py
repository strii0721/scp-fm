import math

import torch

from src.nn.pop_fm.beta.grouped.interval_moments import factor_normal, normal_cross_moment
from src.nn.pop_fm.shared.interval_code import Marginal


def test_closed_form_bernoulli_and_constants():
    m = Marginal(torch.ones(3, 1), torch.ones(3, 1, 8))
    code = m.encode(torch.tensor([[0.0, 0.0, 1.0], [0.0, 2.0, 1.0]]))
    torch.testing.assert_close(
        normal_cross_moment(m, code),
        torch.tensor([0.0, 2 / math.sqrt(2 * math.pi), 0.0]),
    )


def test_normal_piecewise_integral():
    m = Marginal(torch.tensor([[1.0, 3.0]]), torch.tensor([[[0.8, 1.2], [0.9, 1.1]]]))
    code = m.encode(torch.tensor([[1.0], [1.0], [3.0], [0.0], [4.0]]))
    u = (torch.arange(20000, dtype=torch.float32) + 0.5) / 20000
    estimate = (m.draw(code, u[:, None])[:, 0] * torch.special.ndtri(u)).mean()
    torch.testing.assert_close(
        normal_cross_moment(m, code)[0], estimate, atol=0.00005, rtol=0.0
    )


def test_factor_projection_and_zero_gain():
    noise = torch.eye(2)
    base = torch.tensor([[2.0], [3.0]])
    y = factor_normal(
        noise, base, torch.tensor([[2.0], [0.0]]), torch.tensor([1.0, 0.0])
    )
    torch.testing.assert_close(y, torch.tensor([[2.0, 0.0], [3.0, 1.0]]))
