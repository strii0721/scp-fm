import numpy as np
import pytest
import torch

from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.separated import Separated


def test_separate(tmp_path):
    q = np.linalg.qr(np.random.default_rng(11).normal(size=(24, 8)))[0]
    args = (q, [3, 8, 13], np.ones(8))
    with pytest.raises(ValueError):
        Separated(*args, np.ones((24, 6)))
    torch.manual_seed(2610)
    old = IntervalBlocks(*args)
    torch.manual_seed(2610)
    m = Separated(*args, q)
    for k, p in old.named_parameters():
        torch.testing.assert_close(dict(m.named_parameters())[k], p)
    x = torch.randn(26, 24)
    u = torch.randn(26, 9)
    delta = torch.randn(26, 3)
    with torch.no_grad():
        m.coefficient.bias.fill_(0.5)
        torch.nn.init.normal_(m.gates[-1].weight, std=0.1)
    y = m.modulate(x, u, delta)
    torch.testing.assert_close(m.project(y), 0.5 * m.project(x), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        m.modulate(m.project(x), u, delta), 0.5 * m.project(x), atol=1e-6, rtol=1e-5
    )
    m.save(tmp_path / "split.pt", np.ones(8))
    b, _ = Separated.load(tmp_path / "split.pt")
    torch.testing.assert_close(y, b.modulate(x, u, delta))
