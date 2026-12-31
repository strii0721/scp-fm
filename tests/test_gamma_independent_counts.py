import torch
from src.nn.pop_fm.gamma.count_moments import CountMoments


def test_moments_counts():
    torch.manual_seed(4)
    model = CountMoments(61, seed=17, width=23, markers=5, cap=12)
    x = torch.randint(0, 5, (2, 12, 61)).float()
    x[1, 9:] = x[1, 0].clone()
    p = model.encode(x)
    assert torch.allclose(model.encode(x.flip(1).repeat(1, 2, 1)), p)
    s, prob, ranks, _, error = model.recover(p)
    assert ranks.tolist() == [12, 9]
    assert error.max() < 1e-6
    for i in range(2):
        assert torch.cdist(s[i,:ranks[i]], x[i].double()).amin(-1).max() < 1e-6
    assert (prob[1].max()-1/3).abs() < 1e-7
    y = model.decode(p[[0,0]], 39, 431)
    assert y.shape == (2,39,61) and torch.equal(y[0], y[1])
