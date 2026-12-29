import numpy as np
import pytest

from src.nn.pop_fm.beta.grouped.grouped_population import boundaries, select_paired


def test_bounds_and_selection():
    assert boundaries([], 1) == []
    np.testing.assert_allclose(boundaries([0, 1, 7, 9], 2), [4.25])
    assert select_paired({1: [2, 2, 2], 2: [1, 1, 1], 4: [1, 1, 0.99]}) == 2
    assert select_paired({1: [3, 3], 2: [1, 1]}) == 2
    with pytest.raises(ValueError):
        select_paired({1: [1.0]})
