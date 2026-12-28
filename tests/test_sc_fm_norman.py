"""Check denominators, centering, group pooling and split isolation."""

import numpy as np
import pytest
import torch

from src.evaluation.sc_fm.means import pooled_scores, score_population, summarize
from src.nn.sc_fm.target_flow import TargetVelocity, conditions
from src.utils.config import load_config


def sample(seed=9):
    names = ["s", "a", "b", "c"]
    groups = dict(zip(names, ["S", "D0", "D1", "D2"], strict=True))
    truth = np.arange(40).reshape(4, 10).astype(float)
    control = np.ones(10)
    predictions = dict(
        exact=truth,
        control=np.broadcast_to(control, truth.shape),
        common=truth + 2,
        fixed=truth.mean(0, keepdims=True).repeat(4, 0),
    )
    table = score_population(1, seed, names, groups, control, truth, predictions, axes=np.eye(10))
    return table, {(1, name): group for name, group in groups.items()}


def test_centering_and_control_reference():
    table, _ = sample()

    def scores(m):
        return pooled_scores([r for r in table if r["method"] == m])

    assert scores("exact")["q"] == scores("exact")["qc"] == 0
    assert scores("exact")["r2"] == scores("exact")["wins"] == 1
    assert scores("common")["q"] > 0
    assert scores("common")["qc"] == 0
    assert scores("common")["energy"] == 2 * 4 * 10
    assert scores("fixed")["qc"] == scores("control")["qc"] == 1
    assert scores("control")["q"] == 1
    assert scores("control")["wins"] == 0
    assert scores("common")["q"] == pytest.approx(160 / np.sum((np.arange(40) - 1) ** 2))


def test_require_all_registered_conditions(tmp_path):
    table, groups = sample()
    methods = ("exact", "common", "control", "fixed")
    summary = summarize(table, groups, [9], methods, (), tmp_path)
    assert len(summary) == 4
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(table[:-1] + [table[0]], groups, [9], methods, (), tmp_path)
    with pytest.raises(ValueError, match="seeds"):
        summarize(table, groups, [9, 10], methods, (), tmp_path)


def test_mean_velocity_keeps_gene_dim_and_zeros_initially():
    cfg = load_config("configs/base/sc_fm_norman.yaml")["sc_fm"]
    model = TargetVelocity(1, 13, cfg)
    p = torch.randn(2, 1, 13)
    table = torch.randn(7, cfg["control_features"] + 1)
    ids = torch.tensor([[0, -1], [1, 2]])
    assert torch.equal(
        model(p, torch.zeros(2), torch.ones(2), *conditions(table, ids)), torch.zeros_like(p)
    )
