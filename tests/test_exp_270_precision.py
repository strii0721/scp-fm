import torch

from src.evaluation.pop_fm.precision_270 import log_expected
from src.nn.pop_fm.alpha.neural_population import MAX_EXPRESSION


def test_capped_expectation_has_finite_limits():
    mu = torch.tensor([-1e6, 1e6, 0.0])
    sd = torch.tensor([0.0, 0.0, -2.0])
    out = log_expected(torch.zeros_like(mu), mu, sd)
    assert out[0] == 0 and out[1] == 0.5 * MAX_EXPRESSION
    assert 0.50 < out[2] < 0.51
