"""Use a finer tree at exactly the same population dimensionality."""

from pathlib import Path

import numpy as np

from src.evaluation.pop_fm.epsilon.block_accuracy import evaluate_accuracy, report
from src.evaluation.pop_fm.epsilon.block_reconstruction import fit_blocks
from src.nn.pop_fm.epsilon.fit_spectrum import spectrum
from src.utils.io import atomic_json_save

__all__ = ["evaluate", "report"]


def evaluate(cfg, data, models, li, home, device):
    pc, meta = spectrum(cfg, data, device)
    net, extra = fit_blocks(cfg, data, pc, li, home, device)
    path = Path(cfg["audit"]["dictionary"]) / data.name / "dictionary.npz"
    with (
        np.load(path, allow_pickle=False) as old,
        np.load(extra[0], allow_pickle=False) as new,
    ):
        np.testing.assert_array_equal(old["selected"], new["selected"])
        np.testing.assert_array_equal(old["genes"], new["genes"])
    info = home / "diagnostic.json"
    atomic_json_save(
        {"fit": meta, "code_f32": net.size, "projections": net.width}, info
    )
    return [*extra, info, *evaluate_accuracy(cfg, data, net, li, home, device)]
