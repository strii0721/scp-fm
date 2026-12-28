import pytest

from src.evaluation.pop_fm.epsilon.half_gene_budget import dimension
from src.nn.pop_fm.epsilon.spectral_population import packed_size


def test_half_size_subspace():
    d = dimension(6836, 128, 4, 286096)
    assert d == 3418
    assert packed_size(6836, 4, 128, d) == 512638
    with pytest.raises(ValueError):
        dimension(16, 128, 4, 1000)
