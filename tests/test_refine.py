from types import SimpleNamespace

import numpy as np
import torch

from src.cli.pop_fm.reconstruction.refine_train import update_schedule
from src.data.pop_fm.refine import RefineData
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.refine_scores import aggregate, score_batch
from src.utils.config import load_config


def test_schedule_signed():
    spec = load_config("configs/base/pop_refine.yaml")["train"]
    state = {"lr": spec["lr"], "reference": None, "wait": 0}
    for epoch in range(1, 11):
        assert update_schedule(state, epoch, -1.0 - epoch * 0.1, spec) is None
    assert state["reference"] == -2
    for epoch in range(11, 30):
        assert update_schedule(state, epoch, -2.0001, spec) is None
    assert update_schedule(state, 30, -2.0001, spec) == "early_stopping"
    assert state["lr"] == spec["lr"] / 16
    assert state["wait"] == 20


def test_fixed_samples():
    data = RefineData.__new__(RefineData)
    data.cells = 4
    data.genes = 3
    x = np.arange(60, dtype=np.float32).reshape(20, 3)
    counts = np.arange(80, dtype=np.uint16).reshape(20, 4)
    data.lines = [SimpleNamespace(x=x, counts=counts)]
    data.groups = {"valid": [[np.arange(10), np.arange(10, 20)]]}
    first = data.plan("valid", 3, 2, 12123)
    np.testing.assert_array_equal(first, data.plan("valid", 3, 2, 12123))
    for idx, (a, b) in enumerate(data.batches(first, torch.device("cpu"))):
        ids = first[idx, :, 1:]
        assert (np.diff(np.sort(ids), axis=1) > 0).all()
        np.testing.assert_array_equal(a.numpy(), x[ids])
        np.testing.assert_array_equal(b.numpy(), counts[ids])


def test_fixed_reference_and_aggregation():
    x = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
    stats = {
        "selected": np.arange(3),
        "components": np.eye(6),
        "mean": np.zeros(6),
        "directions": np.eye(6),
        "mmd_bandwidths": [10, 20, 40],
    }
    arr = score_batch({"pop": x.copy()}, x, stats, np.ones((2, 3), bool))["pop"]
    assert (arr[:, METRICS.index("mmd2")] < 0).all()
    assert np.count_nonzero(arr) == 2
    first = np.ones((2, 3, 20, 9))
    other = np.full((5, 3, 20, 9), 5.0)
    np.testing.assert_array_equal(aggregate([first, other]), np.full(9, 3.0))
