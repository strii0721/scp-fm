import torch
from src.nn.pop_fm.beta.population_counts import CompactCounts, sparse_inverse


def test_beta_compact_inverse_and_nonnegative_margins():
    torch.manual_seed(10)
    p=128
    d=torch.double
    w=torch.linalg.qr(torch.randn((64,12),dtype=d)).Q.T
    a=torch.randn(2,2,12,dtype=d)
    assert torch.allclose(sparse_inverse(a,w,0.1)@w.T,a)
    state=dict(avg=torch.ones(p,dtype=d),scale=torch.ones(p,dtype=d),order=torch.arange(p),
               axes=torch.linalg.qr(torch.randn(p,96,dtype=d)).Q,hv=torch.arange(8),
               w=w,noise=torch.full((1,2,1),.2,dtype=d),depth_cuts=torch.linspace(3,8,31,dtype=d),
               depth_levels=torch.linspace(3,8,32,dtype=d),ntc_depth=torch.tensor(250.,dtype=d),
               marker=torch.randn(p,8,dtype=d),centers=torch.randn(16,48,dtype=d),
               comp_cuts=torch.linspace(-200,200,15,dtype=d).expand(8,-1),location=0.,spread=1.)
    m=CompactCounts(state)
    x=torch.randint(0,5,(2,32,p))
    code=m.encode(x)
    assert code.shape[1]==sum(m.sizes)
    assert torch.allclose(code,m.encode(x.flip(1).repeat(1,2,1)),atol=1e-7)
    y,r=m.decode(code[[0,0]],37,410,audit=True)
    assert y.shape == (2,37,p)
    assert (r[:,0]>=r[:,1]).all()
    assert torch.equal(y[0],y[1])
    assert (y>=0).all() and (y.sum(-1)>0).all() and torch.equal(y,y.round())
