from types import SimpleNamespace

import numpy as np
import pytest

from src.cli.verify_populations import describe, reference


def test_report_only_including_boundary():
    block = np.array([[0, 1, 2], [3, 2, 1], [0, 0, 1]], dtype=np.float32)
    original = block.copy()
    assert describe(block, 2) == {
        "cells": 3,
        "max_value": 3.0,
        "cells_above": 1,
        "expression_sum": 10.0,
        "sum_in_cells_above": 6.0,
    }
    np.testing.assert_array_equal(block, original)


def test_test_ceiling_excludes_other_rows(tmp_path):
    path = tmp_path / "test_reference.json"
    pop = SimpleNamespace(
        test={"a": [0, 1], "b": [2]},
        identity="one",
        x=np.asarray([[1, 2], [0, 4], [5, 3], [100, 200]]),
    )
    assert reference(pop, path) == 5
    pop.identity = "other"
    with pytest.raises(ValueError):
        reference(pop, path)
