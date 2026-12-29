import pytest
import torch

from src.nn.sc_fm.population_loss import cosine, energy, kernel_mmd


def test_u_estimates():
    # Two independent conditions. Within each, two scalar observations.
    x = torch.tensor([[[1.0], [2.0]], [[4.0], [8.0]]])
    y = torch.tensor([[[3.0], [4.0]], [[4.0], [8.0]]])
    torch.testing.assert_close(energy(x, y), torch.tensor([2.0, -4.0]))
    torch.testing.assert_close(kernel_mmd(x, y), torch.tensor([3.5, -8.0]))
    goal = []
    for u, v in zip(x, y, strict=True):

        def k(a, b):
            return torch.mean(torch.exp(-0.5 * (a - b) ** 2 / torch.tensor([1.0, 4.0])))

        goal.append(k(*u) + k(*v) - sum(k(a, b) for a in u for b in v) / 2)
    torch.testing.assert_close(
        kernel_mmd(x, y, torch.tensor([1.0, 2.0])), torch.stack(goal)
    )
    with pytest.raises(ValueError):
        kernel_mmd(x[:, :1], y[:, :1])


def test_shared_gradient():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    a = x.square().sum()
    assert abs(cosine(a, -a, [x])[-1] + 1) < 1e-6
    assert cosine(a, 0 * a, [x])[-1] is None
    a.backward()
    torch.testing.assert_close(x.grad, 2 * x)
