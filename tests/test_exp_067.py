import numpy as np

from src.evaluation.aligned_overlap import summarize
from src.utils.config import load_config


def test_decomposition_identity():
    cfg = load_config("configs/experiments/exp_067.yaml")
    assert cfg["precision"] == [32] and cfg["sampling_stream"] == 56
    z = [
        {"d32": 0.7, "aligned": 0.8, "real": 0.5},
        {"d32": 0.6, "aligned": 0.6, "real": 0.7},
    ]
    out = summarize(z, np.array([[0, 1], [1, 0]]))[0]
    assert np.isclose(out["restoration_delta"], -0.05)
    assert np.isclose(out["sampling_delta"], 0.1)
    assert np.isclose(out["total_delta"], 0.05)
