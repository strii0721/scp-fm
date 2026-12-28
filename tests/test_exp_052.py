from types import SimpleNamespace

import numpy as np

from src.nn.pop_fm.epsilon.block_population import BlockPopulation
from src.utils.config import load_config


def test_expression_width():
    cfg = load_config("configs/experiments/exp_052.yaml")
    q = cfg["dictionary"]["genes_per_block"]
    assert q == 2
    g = cfg["dataset"]["genes"]
    w = cfg["dataset"]["cells"]
    pc = {"location": np.zeros(g), "loadings": np.zeros((g, w)), "variance": np.ones(w)}
    model = BlockPopulation(pc, w, SimpleNamespace(width=q), "cpu")
    assert model.size == 474462
