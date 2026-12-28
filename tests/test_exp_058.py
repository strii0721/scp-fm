import numpy as np
import torch

from src.nn.pop_fm.epsilon.block_population import BlockTree, fit_dictionary
from src.utils.config import load_config


def test_larger_dictionary_keeps_training_patterns():
    cfg = load_config("configs/experiments/exp_058.yaml")
    assert cfg["dictionary"] == {"genes_per_block": 2, "depth": 16}
    x = np.random.default_rng(9).random((1024, 2), dtype="f4")
    x[x < 0.5] = 0
    first, second = [BlockTree.load(fit_dictionary(x, d), "cpu") for d in (12, 16)]
    x = torch.tensor(x)
    assert len(second.centers) == 65536
    assert torch.equal(first.encode(x), second.encode(x) // 16)
    recon = second.centers[second.encode(x).flatten()]
    assert torch.equal(recon > 0, x > 0)
