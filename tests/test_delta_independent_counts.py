import torch
from src.nn.pop_fm.delta.count_diagnostic import continuous, canonical, decompose, reassemble, diagnostic


def test_allocation_is_separate():
    x = torch.tensor([[257,0,0,0],[1,256,0,0],[0,1,1,0],[2,0,0,0]])
    y = canonical(x)
    assert torch.equal(y,x[[2,3,1,0]])
    assert torch.equal(y,canonical(x.flip(0)))
    z, record = decompose(y[None])
    assert torch.equal(z,continuous(x[None].repeat(1,2,1)))
    assert torch.equal(reassemble(z,record),y[None])
    assert diagnostic(y[None],7,17)[0].shape == (1,7,4)
    # Matching per-gene totals and detection rates do not determine co-expression.
    p = torch.tensor([[1,1,0],[0,0,1]])
    q = torch.tensor([[1,0,1],[0,1,0]])
    assert torch.equal(continuous(p[None]),continuous(q[None]))
    assert not torch.equal(canonical(p),canonical(q))
