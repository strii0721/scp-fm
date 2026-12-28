import numpy as np
import pytest
import torch

from src.cli.sc_fm.exp_001 import mean_projection, project
from src.utils.config import load_config


def test_readout_recovers_training_axis_means():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(13, 11))
    b = rng.normal(size=11)
    u = np.linalg.qr(rng.normal(size=(11, 6)))[0]
    scale = np.arange(1, 7, dtype=float)
    h = np.c_[np.ones(len(x)), ((x - b) @ u) / scale]
    r = h.T @ h / len(h)
    endpoint = np.c_[r, rng.normal(size=(len(r), 20))]
    pred = mean_projection(torch.from_numpy(endpoint), torch.from_numpy(scale))
    np.testing.assert_allclose(pred.numpy(), project(x.mean(0), b, u), atol=1e-12)
    endpoint[0, 0] = 0
    with pytest.raises(ValueError):
        mean_projection(torch.from_numpy(endpoint), torch.from_numpy(scale))


def test_original_compatibility():
    cfg = load_config("configs/experiments/sc_fm/exp_001.yaml")
    original = load_config(cfg["source"]["config"])
    assert cfg["cellflow"] == original["cellflow"]
    assert cfg["runtime"]["output_root"] != original["runtime"]["output_root"]
    assert cfg["seeds"] == original["seeds"]
