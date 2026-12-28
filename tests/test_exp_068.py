import numpy as np

from src.evaluation.pop_fm.epsilon.cross_precision import summarize
from src.utils.config import load_config


def test_ratio_uses_total_entries():
    cfg = load_config("configs/experiments/exp_068.yaml")
    assert cfg["precision"] == [32, 64] and cfg["sampling_stream"] == 56
    rows = [
        {
            "d32": 0.8,
            "d64": 0.9,
            "wrong_32": 1,
            "entries_32": j,
            "absent_32": 0,
            "bytes_32": 5,
            "wrong_64": 0,
            "entries_64": j,
            "absent_64": 0,
            "bytes_64": 7,
        }
        for j in (2, 8)
    ]
    a, b = summarize(rows, np.array([[0, 0], [1, 1]]))
    assert a["err"] == 0.2 and b["err"] == 0 and a["delta"] is None
    assert np.isclose(b["delta"], 0.1)
