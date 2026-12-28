import numpy as np

from src.data.pop_fm.reserved_conditions import report_config, reserved_draws
from src.evaluation.pop_fm.reconstruction.fixed_resampling import new_reference
from src.utils.config import load_config


def test_reserved_inputs_and_independent_references():
    cfg = load_config("configs/experiments/exp_062.yaml")
    assert cfg["audit"]["dictionary"] == "outputs/exp_058"
    assert cfg["audit"]["replicates"] == 100 and cfg["audit"]["reference_draws"] == 1000
    assert report_config(cfg, pairs=False)["dataset"]["conditions"] == [39, 51, 97]
    assert cfg["dataset"]["conditions"] == [26, 23, 22]
    cfg["reserved"]["conditions"] = [2]
    keys, ids = reserved_draws(
        cfg, 0, {"a": np.arange(128), "b": np.arange(128, 520)}, pairs=False
    )
    assert keys == ["a", "b"]
    y = new_reference(cfg, ids[:, 0], 0)
    assert y.positions.shape == (2, 20, 3, 1000, 128)
    np.testing.assert_array_equal(y.input_ids, ids[:, 0])
    assert np.all(y.positions < 128)
    assert np.all(np.sort(y.input_ids[0], axis=-1) == np.arange(128)[None])
    assert np.unique(y.positions[0, 0, 0, 0]).size < 128
