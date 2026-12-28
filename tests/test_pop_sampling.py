"""The two Pop-FM evaluations share full-condition query samples."""

import numpy as np
import pytest

from src.data.sampling.pop_sampling import draw_pairs

STREAM = {"seed": 12121, "line": 1, "condition": 2}


def test_shared_prefix_and_full_condition_permutations():
    rows = np.arange(514, dtype=np.int32) * 3 + 7
    pairs = draw_pairs(rows, 128, 100, **STREAM)
    short = draw_pairs(rows[::-1], 128, 20, **STREAM)
    assert pairs.shape == (2, 100, 128) and pairs.dtype == np.int64
    np.testing.assert_array_equal(short, pairs[:, :20])
    for both in pairs.transpose(1, 0, 2):
        assert np.unique(both).size == 256
    # A cell may switch roles between rounds. Neither role has a fixed half.
    for side in pairs:
        np.testing.assert_array_equal(np.unique(side), rows)


def test_exactly_two_batches_and_stream_identity():
    rows = np.arange(16)
    draws = draw_pairs(rows, 8, 5, **STREAM)
    for r, both in enumerate(draws.transpose(1, 0, 2)):
        expected = np.random.default_rng([12121, 1, 2, r]).permutation(rows)
        np.testing.assert_array_equal(both.ravel(), expected)
        np.testing.assert_array_equal(np.sort(both.ravel()), rows)
    for key, value in STREAM.items():
        changed = {**STREAM, key: value + 1}
        assert not np.array_equal(draws, draw_pairs(rows, 8, 5, **changed))


@pytest.mark.parametrize(
    "rows",
    [[0, 1, 2], [0, 1, 1, 3], [-1, 2, 3, 4], [[1, 2], [3, 4]], [0.5, 1, 2, 3]],
)
def test_invalid_rows(rows):
    with pytest.raises(ValueError):
        draw_pairs(rows, 2, 3, **STREAM)


@pytest.mark.parametrize(
    "bad", [{"rounds": 0}, {"cells": 0}, {"condition": -1}, {"line": 1.5}]
)
def test_invalid_sizes_or_stream(bad):
    with pytest.raises(ValueError):
        draw_pairs(np.arange(8), **{"cells": 4, "rounds": 1, **STREAM, **bad})
