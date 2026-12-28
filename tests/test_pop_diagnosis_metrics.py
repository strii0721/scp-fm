import numpy as np
import pytest
import torch
from scipy.stats import false_discovery_control, mannwhitneyu

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import (
    DE,
    Sample,
    comparison,
    de,
    ordered_sig,
    rank_effect,
)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@pytest.mark.parametrize("n,m", [(3, 5), (128, 73), (1171, 2000)])
def test_rank_ties_against_reference(n, m, device):
    rng = np.random.default_rng(21)
    x = rng.integers(0, 4, size=(n, 20)).astype("f")
    c = rng.integers(0, 5, size=(m, 20)).astype("f")
    c[:, :2] = 0
    x[:, 0] = 0
    x[:, 2] = 0
    x[:, 3:6] = rng.normal(5, 0.4, (n, 3))
    a, b = Sample.from_cells(x, device), Sample.from_cells(c, device)
    result = de(a, b, 0.05)
    effect = (
        rank_effect(torch.tensor(x.T.copy(), device=device), b.ordered).cpu().numpy()
    )
    # SciPy 1.17 preserves float32 on float32 inputs. Rank sums and the
    # reference division must use float64, like the statistic under test.
    u, p = mannwhitneyu(
        x.astype("d"), c.astype("d"), axis=0, method="asymptotic", use_continuity=True
    )
    # Twice U is integral even in the presence of ties. GPU division via
    # the reciprocal can round to the adjacent float64 value.
    np.testing.assert_array_equal(np.rint(effect * (2 * n * m)), 2 * u)
    np.testing.assert_array_equal(result.u, u / (n * m))
    np.testing.assert_array_max_ulp(effect, result.u, maxulp=1)
    np.testing.assert_allclose(result.q, false_discovery_control(p), atol=1e-14)
    assert (
        result.log_fc[0] == 0
        and result.log_fc[1] == np.inf
        and result.log_fc[2] == -np.inf
    )


def test_rank_and_detection():
    q = np.array([0.09, 0.04, 0.01, 0.04, 0.01])
    top = ordered_sig(q, np.array([999, -3, 2, -3, np.inf]), 0.05)
    np.testing.assert_array_equal(top, [4, 1, 3, 2])

    def fake(order):
        return DE(q, q, q, q, np.array(order))

    assert comparison(fake([0, 1, 3, 4]), fake(top), 3) == (2 / 3, 2 / 3)
    assert comparison(fake([1, 2, 0]), fake(top), 3) == (1 / 3, 2 / 3)
    assert comparison(fake([2]), fake(top), 100) == (0, 1)
    assert comparison(fake([]), fake(top), 100) == (0, None)
