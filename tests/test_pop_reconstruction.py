"""Check §4.3 reconstruction scores, paired sampling, and target-level inference."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.pop_fm.run_pop_fm_val import job_id
from src.evaluation.pop_fm import pop_fm_eval as reconstruction
from src.evaluation.pop_fm.metrics.pop_stats import group_average, target_bootstrap
from src.evaluation.pop_fm.pop_fm_eval import (
    ERRORS,
    compare,
    comparison_report,
    evaluate,
    features,
    paired_intervals,
    rms,
)


def identity_stats():
    return {
        "selected": np.arange(3),
        "mean": np.array([1, 1, 2]),
        "components": np.eye(3),
        "directions": np.eye(3),
    }


def test_five_metrics_match_direct_calculations():
    u = np.array([[[0, 1, 0], [2, 1, 2], [4, 1, 0], [6, 1, 3]]], dtype="f")
    v = np.array([[[0, 1, 9], [1, 3, 9], [2, 5, 9], [3, 7, 9]]], dtype="f")
    stats = identity_stats()
    a, b = features(u, stats), features(v, stats)
    actual = compare(a, b)
    assert set(actual) == set(ERRORS)
    diff = np.sort(u, axis=1) - np.sort(v, axis=1)
    np.testing.assert_allclose(rms(a["projections"] - b["projections"]), np.sqrt(np.mean(diff**2)))
    np.testing.assert_allclose(
        actual["centered_sw2"], np.sqrt(np.mean((diff - diff.mean(axis=1, keepdims=True)) ** 2))
    )
    # In the reference only genes 0, 1 vary. Their correlation is 1 vs 0 in U.
    np.testing.assert_allclose(actual["corr_rmse"], 1.0)
    np.testing.assert_allclose(
        actual["zero_mae"], np.mean(abs((u == 0).mean(1) - (v == 0).mean(1)))
    )
    np.testing.assert_allclose(
        actual["variance_mae"], np.mean(abs(u.var(1, ddof=1) - v.var(1, ddof=1)))
    )
    np.testing.assert_allclose(compare(features(u + 3, stats), a)["centered_sw2"], 0, atol=1e-8)
    assert np.isnan(compare(a, features(v * 0, stats))["corr_rmse"]).all()


def test_shared_target_resampled_as_a_unit_with_equal_line_weight():
    rows = [
        {"condition": "shared", "line": "a", "d": 2},
        {"condition": "other", "line": "a", "d": 4},
        {"condition": "shared", "line": "b", "d": 1},
    ]
    result = target_bootstrap(rows, "d", ["a", "b"], 2000, 42)
    assert result["n_conditions"] == 3 and result["n_targets"] == 2
    assert result["estimate"] == 2
    assert set(result["bootstrap"]) == {1.5, 2.0}
    assert result["resampled_empty_lines"] > 0
    with pytest.raises(ValueError, match="Duplicate"):
        target_bootstrap(rows + [rows[0]], "d", ["a", "b"], 10, 42)
    with pytest.raises(ValueError, match="Missing"):
        target_bootstrap(rows[:-1], "d", ["a", "b"], 10, 42)
    assert group_average([{"d": 1}, {"d": None}], [], ["d"]) == [{"d": 1}]
    assert group_average([{"d": None}], [], ["d"]) == [{"d": None}]


def test_individual_intervals_for_paired_models():
    condition = {"condition": "target", "line": "line"}
    for metric, d in zip(ERRORS, [-1, 2, 0, None]):
        valid = d is not None
        condition["pop_" + metric] = 2 + d if valid else None
        condition["baseline_" + metric] = 2 if valid else None
        condition["delta_" + metric] = d
    paired, samples = paired_intervals([condition], ["line"], {"bootstrap": 20, "seed": 42}, "raw")
    assert paired["centered_sw2"]["estimate"] == -1
    assert paired["centered_sw2"]["conclusion"] == "pop"
    assert paired["variance_mae"]["conclusion"] == "raw"
    assert paired["zero_mae"]["conclusion"] == "inconclusive"
    assert paired["corr_rmse"]["conclusion"] == "not_estimable"
    assert "corr_rmse" not in samples


def test_reference_quantile_uses_holdout_mean_and_accepts_equality():
    from src.evaluation.pop_fm.pop_reference import threshold

    real = np.arange(1000, 0, -1)[:, None]
    model = np.mean([[1900], [0]], axis=0)
    result = threshold(model, real, 0.95)
    assert result["rank"] == 950
    assert result["tau"] == result["t_model"] == result["holdout"] == 950
    assert "input" not in result
    assert result["supported"]
    assert not threshold([951], real, 0.95)["supported"]


def test_reference_disjoint_and_independent():
    from src.data.pop_fm.pop_dataset import sample_pair
    from src.evaluation.pop_fm.pop_reference import (
        reference_positions,
        validate_positions,
    )

    pools = (np.arange(256), np.arange(256, 513))
    ids = sample_pair(pools, 128, 3, [23])
    positions = reference_positions(pools, ids, 6, [20])
    validate_positions(positions, pools, ids, 6)
    np.testing.assert_array_equal(positions, reference_positions(pools, ids, 6, [20]))
    assert not np.array_equal(positions, reference_positions(pools, ids, 6, [21]))
    for r in range(3):
        for b in range(6):
            c = np.concatenate([pools[s][positions[r, b, s]] for s in [0, 1]])
            assert len(set(c)) == 128 and not np.intersect1d(c, ids[:, r]).size
    positions[0, 0, 0, 0] = ids[0, 0, 0]
    with pytest.raises(ValueError, match="overlap"):
        validate_positions(positions, pools, ids, 6)


class Decoder(torch.nn.Module):
    """Record the only arguments seen by a decoder and return its input as a control."""

    def __init__(self):
        super().__init__()
        self.noise = []

    def reconstruct_from_population(self, x, n, steps, method, noise):
        assert steps == 30 and method == "heun" and n == 4
        assert torch.max(x) < 4  # No holdout cell ever enters the decoder.
        self.noise.append(noise.clone())
        return x


def test_paired_report_with_one_undefined_round(tmp_path, monkeypatch):
    # The first holdout draw has no variable selected pair, the second has one.
    x = np.repeat(np.arange(4, dtype="f")[:, None], 3, axis=1)
    line = SimpleNamespace(
        name="example",
        control="ctrl",
        stats_path=tmp_path / "stats.npz",
        x=np.concatenate([x, x * 0 + 4, x + 4]),
    )
    # EXP_003/004 compare the two encoders on the training-selected genes
    # only. Gene 1 has a different variance and zero fraction in the input.
    line.x[:4, 1] = 1
    np.savez(line.stats_path, **(identity_stats() | {"selected": np.array([2, 0])}))
    data = SimpleNamespace(cells=4, case="B1", case_index=1)
    ids = np.array([[[0, 1, 2, 3]] * 2, [[4, 5, 6, 7], [8, 9, 10, 11]]])
    monkeypatch.setattr(
        reconstruction, "sampling_plan", lambda *_: [(0, line, "target", "sample", ids)]
    )
    cfg = {
        "preprocess": {"control_label": "ctrl"},
        "evaluation": {
            "task": "comparison",
            "repeats": 2,
            "ode_steps": 30,
            "ode_method": "heun",
            "seed": 21,
            "bootstrap": 40,
            "batch_size": 1,
        },
        "methods": ["pop", "raw"],
        "cells": 4,
        "seeds": [17, 43],
        "cases": ["B1"],
    }
    manifest = {"datasets": [{"name": line.name, "reports": {"B1": {"candidates": ["target"]}}}]}
    root = tmp_path / "jobs"
    for seed in cfg["seeds"]:
        noise = []
        for method in cfg["methods"]:
            model = Decoder()
            dest = root / job_id(("B1", seed, method))
            dest.mkdir(parents=True)
            evaluate(model, data, cfg, seed, dest, torch.device("cpu"))
            noise.append(torch.cat(model.noise))
            with np.load(dest / "draws.npz") as draws:
                np.testing.assert_array_equal(draws["sample"], ids)
        assert torch.equal(*noise)
    comparison_report(cfg, root, tmp_path, manifest=manifest)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["records"] == 4
    assert "sw2" not in summary
    assert summary["skipped_corr_rounds"] == 1  # No double count over methods or seeds.
    assert summary["paired"]["corr_rmse"]["ci"] == [0, 0]
    assert set(summary["paired"]) == set(ERRORS)
    with (tmp_path / "conditions.csv").open() as file:
        (row,) = csv.DictReader(file)
    assert float(row["delta_corr_rmse"]) == 0
    assert row["pop_variance_mae"] == row["baseline_variance_mae"]
    path = dest / "scores.json"
    scores = json.loads(path.read_text())
    assert scores[0]["variance_mae"] == pytest.approx(5 / 3)
    assert scores[1]["variance_mae"] == pytest.approx(0)
    assert [r["zero_mae"] for r in scores] == [0.25, 0.25]
    scores[0]["noise_hash"] = "altered"
    path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="Unpaired"):
        comparison_report(cfg, root, tmp_path, manifest=manifest)
