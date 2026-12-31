import torch
from src.nn.pop_fm.alpha.conditional_nb import ConditionalNB


def test_prior_sampling_and_depth():
    torch.manual_seed(42)
    a = ConditionalNB(41, hidden=32)
    x = torch.randint(0, 4, (2, 8, 41)).float()
    loss, _, _ = a.objective(x)
    loss.backward()
    assert a.encoder.centers.grad.norm() > 0
    a.eval()
    code = a.encode(x)
    assert code.shape == (2, 33*512)
    assert torch.allclose(a.encode(x.repeat(1, 2, 1).flip(1)), code, atol=1e-5)
    d = torch.arange(12) + 90
    y, m, logp = a.decode(code[[0, 0]], 12, 327, d, audit=True)
    assert torch.equal(y[0], y[1])
    assert torch.allclose(m, d.expand_as(m).double(), rtol=1e-5)
    assert (logp<0).all() and (y.sum(-1)>0).all()
    assert torch.allclose(a.decode(code[[0, 0]], 12, 327, 2*d, audit=True)[1], 2*m)
