"""Check evaluation against direct calculations, including constant genes and unequal lines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.pop_dataset import CellLine, RealData, sample_rows
from src.evaluation.pop_fm_eval import (
    compare,
    evaluate,
    features,
    group_average,
    paired_bootstrap,
    real_report,
)
from src.nn.pop_autoencoder import PopAutoencoder


def test_comparison_matches_direct_sw_and_pearson():
    u = np.array([[[0, 1, 0], [2, 1, 2], [4, 1, 0], [6, 1, 3]]], dtype="f")
    v = np.array([[[0, 1, 9], [1, 3, 9], [2, 5, 9], [3, 7, 9]]], dtype="f")
    stats = {
        "selected": [0, 1, 2],
        "mean": np.array([1, 1, 2]),
        "components": np.eye(3),
        "directions": np.eye(3),
    }
    a, b = features(u, stats), features(v, stats)
    actual = compare(a, b)
    expect = np.sqrt(((np.sort(u, axis=1) - np.sort(v, axis=1)) ** 2).mean())
    np.testing.assert_allclose(actual["sw2"], expect)
    np.testing.assert_allclose(actual["corr_rmse"], 1.0)
    np.testing.assert_allclose(actual["constant_fraction"], 1 / 3)
    np.testing.assert_allclose(actual["zero_mae"], np.mean(abs((u == 0).mean(1) - (v == 0).mean(1))))
    np.testing.assert_allclose(actual["variance_mae"], np.mean(abs(u.var(1, ddof=1) - v.var(1, ddof=1))))
    np.testing.assert_allclose(compare(features(u + 3, stats), a)["centered_sw2"], 0, atol=1e-8)
    assert np.isnan(compare(a, features(v * 0, stats))["corr_rmse"]).all()
    assert compare(a, features(u[:, ::-1], stats))["sw2"][0] == 0


def test_target_bootstrap_equal_weight_across_lines():
    rows = []
    for target, line, delta in [("shared", "a", 2), ("other", "a", 4), ("shared", "b", 1)]:
        for method, score in [("pop", 5 + delta), ("nonlinear", 5)]:
            rows.append(
                {
                    "split": "B",
                    "line": line,
                    "condition": target,
                    "control": False,
                    "method": method,
                    "comparison": "generated_holdout",
                    "sw2": score,
                }
            )
    out = paired_bootstrap(rows, 2000, 42)
    assert out["n_conditions"] == 3 and out["n_targets"] == 2
    assert out["sw2_pop_minus_nonlinear"] == 2
    assert set(out["bootstrap"]) == {1.5, 2.0}
    assert out["resampled_empty_lines"] > 0
    assert group_average(rows, ["line"], ["sw2"])[0]["sw2"] == 6.5


def test_full_pairing_and_splits(tmp_path):
    rng = np.random.default_rng(25)
    line = CellLine.__new__(CellLine)
    line.name = "example"
    line.x = rng.normal(size=(100, 8)).astype("f")
    line.control = "ctrl"
    line.stats_path = tmp_path / "stats.npz"
    np.savez(
        line.stats_path,
        selected=np.arange(4),
        components=np.eye(8)[:3],
        mean=np.zeros(8),
        directions=np.eye(3),
    )
    line.valid = {"val": np.arange(20, 23)}
    line.validation = list(line.valid.values())
    line.test = {"target": (np.arange(23, 50), np.arange(50, 100))}
    line.train = [np.arange(0, 10), np.arange(10, 20)]
    data = RealData.__new__(RealData)
    data.lines, data.cells, data.case_index, data.case = [line], 8, 1, "B1"
    data.gene_dim = 8
    with pytest.raises(ValueError):
        sample_rows(line.valid["val"], 8, rng, allow_replacement=False)
    batches = data.batch("validation", 3, rng)
    assert batches.shape == (3, 8, 8)
    assert len(np.unique(batches.reshape(-1, 8), axis=0)) <= 3
    x, y, background = line.evaluation_indices("target", 8, 20, rng, False)
    assert not np.intersect1d(x, y).size
    assert all(np.unique(draw).size == 8 for draw in np.concatenate([x, y]))
    assert background.max() < 20
    cfg = {
        "evaluation": {
            "repeats": 4,
            "ode_steps": 2,
            "ode_method": "heun",
            "seed": 21,
            "bootstrap": 40,
            "batch_size": 3,
        },
        "methods": ["pop", "nonlinear", "raw"],
        "cells": 8,
        "seeds": [17],
        "cases": ["B1"],
        "smoke": True,
    }
    from src.cli.run_pop_fm_val import job_id

    root = tmp_path / "jobs"
    for method in cfg["methods"]:
        m = PopAutoencoder(
            8,
            {
                "num_centers": 2,
                "latent_dim": 8,
                "enc_hidden_dim": 8,
                "dec_model_dim": 8,
                "dec_heads": 2,
                "dec_layers": 1,
                "dec_param_mode": "v_skip",
            },
            method,
        )
        dest = root / job_id(("B1", 17, method))
        dest.mkdir(parents=True)
        assert evaluate(m, data, cfg, 17, dest, torch.device("cpu")) > 0
    real_report(cfg, root, tmp_path)
    import json

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["records"] == 4 * 4 * 3
    assert summary["primary"]["n_targets"] == 1
    path = dest / "scores.json"
    scores = json.loads(path.read_text())
    scores[0]["paired_hash"] = "altered"
    path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="Unpaired"):
        real_report(cfg, root, tmp_path)
