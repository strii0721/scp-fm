import pytest

from src.evaluation.equal_budget import dimension
from src.nn.spectral_population import packed_size


def test_largest_subspace_within_budget():
    d = dimension(6836, 128, 4, 286096)
    assert d == 1661
    assert packed_size(6836, 4, 128, d) == 285985
    assert packed_size(6836, 4, 128, d + 1) > 286096
    with pytest.raises(ValueError):
        dimension(6836, 128, 4, 20000)
