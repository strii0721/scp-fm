import gzip
import itertools

import numpy as np
import pytest
import torch

from src.evaluation.replay_scores import (
    directions,
    reference_sw2,
    save_generated,
    scores,
)


def test_empirical_distances():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(3, 4, 5))
    ref = rng.normal(size=(2, 3, 4, 5))
    dirs = rng.normal(size=(5, 7))
    result = scores(*map(torch.from_numpy, [x, ref, x @ dirs, ref @ dirs]))
    for r, side in itertools.product(range(3), range(2)):
        a, b = x[r], ref[side, r]
        err = np.sort(a @ dirs, axis=0) - np.sort(b @ dirs, axis=0)
        assert result[r, 0, side] == pytest.approx(np.sqrt(np.mean(err**2)))
        direct = min(
            np.linalg.norm(a - b[list(p)]) / 2 for p in itertools.permutations(range(4))
        )
        assert result[r, 1, side] == pytest.approx(direct)


def test_reference():
    rng = np.random.default_rng(123)
    cells = rng.normal(size=(21, 5))
    ids = rng.integers(0, 21, size=(2, 3, 6))
    positions = rng.integers(0, 21, size=(3, 9, 6))
    real = reference_sw2(*map(torch.from_numpy, [cells, ids, positions]), 4)
    for r, b, s in np.ndindex(real.shape):
        err = np.sort(cells[positions[r, b]], 0) - np.sort(cells[ids[s, r]], 0)
        assert real[r, b, s] == pytest.approx(np.sqrt(np.mean(err**2)))


def test_direction_and_storage(tmp_path):
    cfg = {
        "cases": ["B1", "B2"],
        "replay": {"projection_stream": 211},
        "evaluation": {"directions": 6},
        "preprocess": {
            "datasets": [{"name": "first"}],
            "expected_genes": 29,
            "split_seed": 6427,
        },
    }
    a = directions(cfg, {"case": "B1", "line": "first"})
    assert a.shape == (29, 6)
    np.testing.assert_allclose(np.linalg.norm(a, axis=0), 1.0)
    assert not np.array_equal(a, directions(cfg, {"case": "B2", "line": "first"}))
    path = tmp_path / "generated.npy.gz"
    save_generated(path, a)
    with gzip.open(path) as f:
        np.testing.assert_array_equal(a, np.load(f))
