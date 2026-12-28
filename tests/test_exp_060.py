import csv
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.epsilon.second_population import (
    fresh_stream,
    other_input,
    report,
)
from src.utils.config import load_config


def test_inputs_are_disjoint_and_fresh():
    cfg = load_config("configs/experiments/exp_060.yaml")
    assert cfg["audit"]["dictionary"] == "outputs/exp_058"
    x = np.arange(48).reshape(2, 2, 3, 4)
    data = SimpleNamespace(
        inputs=SimpleNamespace(input_ids=x[:, 0]),
        pairs=dict(enumerate(x)),
        labels=[0, 1],
    )
    y = other_input(cfg, data, 0)
    np.testing.assert_array_equal(y.input_ids, x[:, 1])
    assert y.positions.shape == (2, 3, 3, 1000, 4)
    assert not np.array_equal(y.positions, other_input(cfg, data, 1).positions)
    assert fresh_stream(cfg)["evaluation"]["seed"] != cfg["evaluation"]["seed"]
    x[0, 1, 0, 0] = x[0, 0, 0, 1]
    with pytest.raises(ValueError, match="shared"):
        other_input(cfg, data, 0)


def test_bounds_for_second_member_ignore_previous_input(tmp_path):
    cfg = load_config("configs/experiments/exp_060.yaml")
    cfg["dataset"].update(conditions=[1], cells=4)
    cfg["evaluation"].update(reconstruction_rounds=2)
    root = tmp_path / "a"
    root.mkdir()
    schema = {"targets": ["t"], "metrics": METRICS, "seeds": [17, 43, 89]}
    ref = np.broadcast_to(np.arange(1000).reshape(-1, 1), (1, 2, 3, 1000, len(METRICS)))
    np.savez(
        root / "reference.npz",
        scores=ref,
        valid=np.ones((1, 2, 3), bool),
        ids=np.zeros((1, 2, 4)),
        means=ref[0, 0, 0],
        **schema,
    )
    x = ref[:, :, :, :100]
    np.savez(
        root / "replicates.npz",
        scores=x,
        means=x[0, 0, 0],
        initial_means=x[0, 0, 0, :2],
        **schema,
    )
    report(cfg, ["a"], tmp_path, np.zeros(len(METRICS)))
    with (tmp_path / "tau.csv").open() as f:
        assert set(next(csv.DictReader(f)).values()) == {"949.0"}
