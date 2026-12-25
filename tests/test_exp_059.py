import pytest
import torch

from src.evaluation.count_spacing import calibrate


def test_count_spacing_uses_only_the_output():
    a = torch.tensor([[0.0, 0.3, 0.9, 0.6], [0.0, 0.0, 0.0, 0.0], [0.8, 0.4, 0.4, 1.6]])
    torch.testing.assert_close(calibrate(a.log1p()), a.log1p())
    a[0, 3] += 0.03
    out = calibrate(a.log1p())
    assert torch.equal(a > 0, out > 0)
    torch.testing.assert_close(out[0].expm1(), torch.tensor([0.0, 0.3, 0.9, 0.6]))
    with pytest.raises(ValueError):
        calibrate(-a)
