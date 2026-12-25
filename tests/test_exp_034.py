import pytest
import torch

from src.nn.gene_energy import penalty


@pytest.mark.parametrize("n", [3, 17, 128])
def test_energy_matches_direct_and_gradient(n):
    g = torch.Generator().manual_seed(77)
    raw = torch.randn(2, n, 13, generator=g, requires_grad=True)
    a = raw.relu()
    b = torch.randn(2, n, 13, generator=g).relu()

    def between(x, y):
        return (x[:, :, None] - y[:, None, :]).abs().mean()

    direct = 2 * between(a, b) - between(a, a) - between(b, b)
    actual = penalty(a, b)
    torch.testing.assert_close(actual, direct)
    torch.testing.assert_close(
        *[torch.autograd.grad(v, raw, retain_graph=True)[0] for v in (actual, direct)],
        atol=1e-7,
        rtol=2e-5,
    )
    torch.testing.assert_close(penalty(a, a), torch.tensor(0.0))
    torch.testing.assert_close(penalty(a.flip(1), b), actual)


def test_small_positive_gene():
    a = torch.zeros(1, 4, 2)
    b = a.clone()
    b[:, :, 0] = 0.001
    assert penalty(b, a).item() == pytest.approx(0.001)
