import torch

from src.nn.rank_decoder import reorder


def test_rearrange_preserves_marginal():
    values = torch.tensor([[0.0, 10.0], [1.0, 12.0], [4.0, 9.0], [0.0, 38.0]])
    scores = torch.tensor([[-1.0, 2.0], [-1.2, 1.0], [3.0, -5.0], [0.5, 0.0]])
    out = reorder(values, scores)
    assert torch.equal(out.sort(0).values, values.sort(0).values)
    assert torch.equal(out.gather(0, scores.argsort(0)), values.sort(0).values)
    assert torch.equal(out[0], torch.tensor([0.0, 38.0]))
