import numpy as np
import pytest
import torch

from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.reference import deviation, refine, rk4


class Field(torch.nn.Module):
    def forward(self, x, t, h, c):
        return c * x


def test_rk4():
    x = torch.randn(12, 5)
    c = torch.linspace(-1.8, 1.6, len(x))[:, None]
    y, a, b, n = refine(Field(), x, c)
    torch.testing.assert_close(y, x.double() * c.double().exp(), rtol=2e-7, atol=1e-9)
    assert n >= 64 and a.max() > b.max() and b.max() < 1e-6
    with pytest.raises(ValueError):
        rk4(Field(), x, c, 0)


def test_net_dtype_preserved():
    m = IntervalBlocks(np.eye(18)[:, :4], [6, 12], np.ones(4), 20)
    v, n = deviation(m, torch.randn(6, 18), torch.randn(6, 4))
    assert m.q.dtype == torch.float32 and v.shape == (6, 8) and v.max() == 0 and n == 64
