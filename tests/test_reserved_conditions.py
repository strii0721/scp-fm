import numpy as np
import pytest

from src.data.pop_fm.reserved_conditions import report_config, reserved_draws


def test_untouched_targets_and_retrieval_pairs():
    cfg = {
        "dataset": {"cells": 4, "conditions": [7]},
        "reserved": {"paired": [2], "conditions": [3], "stream": 1},
        "evaluation": {"seed": 123, "reconstruction_rounds": 20},
        "audit": {"rounds": 100},
    }
    groups = {"y": np.arange(5), "a": np.arange(7, 15), "b": np.arange(20, 29)}
    for paired in (False, True):
        ks, ids = reserved_draws(cfg, 0, groups, pairs=paired)
        assert ks == (["a", "b"] if paired else ["a", "b", "y"])
        r = 100 if paired else 20
        assert ids.shape == (len(ks), 1 + int(paired), r, 4)
        for key, x in zip(ks, ids, strict=True):
            assert np.isin(x, groups[key]).all()
            assert np.all(
                np.diff(np.sort(x.transpose(1, 0, 2).reshape(r, -1), axis=1), axis=1)
                > 0
            )
        assert report_config(cfg, pairs=paired)["dataset"]["conditions"] == [len(ks)]
        assert cfg["dataset"]["conditions"] == [7]
    with pytest.raises(ValueError, match="eligible"):
        reserved_draws(cfg, 0, {"a": np.arange(42)}, pairs=True)
