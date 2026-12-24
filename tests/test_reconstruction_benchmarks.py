"""Regression tests for the two Norman H5AD aggregation rules."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli import reconstruction as job
from src.data.population_batches import PopulationBatches
from src.evaluation import biolord, cellflow


def test_all_validation_conditions_and_variable_sizes():
    data = SimpleNamespace(
        x=np.arange(45, dtype=np.float32).reshape(15, 3),
        train={"control": np.arange(3)},
        valid={"a": np.arange(3, 5), "b": np.arange(5, 10)},
        test={"t": np.arange(10, 15)},
    )
    cfg = {"cells": 4, "evaluation": {"seed": 123, "rounds": 2}}
    obj = PopulationBatches(data, cfg, 1, data.train, data.valid)
    plan = obj.plan("valid", 12, "all", 123)
    assert plan.shape == (12, 2, 4)
    assert (plan[:, 0, 2:] == -1).all()
    blocks, _ = next(obj.batches(plan, "cpu"))
    assert [tuple(x.shape) for x in blocks] == [(1, 2, 3), (1, 4, 3)]
    for index, x in enumerate(blocks):
        torch.testing.assert_close(
            x[0], torch.from_numpy(data.x[plan[0, index, : x.shape[1]]])
        )


def test_cellflow_aggregates_conditions_before_rounds(tmp_path):
    cfg = {
        "benchmark": "cellflow",
        "cellflow": {"splits": [1, 2]},
        "seeds": [17, 43],
        "evaluation": {"rounds": 2},
    }
    for sid, values in [(1, [1, 2, 3]), (2, [100])]:
        for seed in [None, 17, 43]:
            for r in range(2):
                sub = "sampled" if seed is None else f"runs/seed_{seed}"
                d = tmp_path / f"split_{sid}" / sub / f"round_{r:02d}"
                d.mkdir(parents=True)
                with (d / "results.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        [
                            "condition",
                            "group",
                            "candidate_cells",
                            "reference_cells",
                            "r2",
                            "e",
                        ]
                    )
                    for g in cellflow.GROUPS:
                        for x in values:
                            score = x + r + (seed or 0)
                            w.writerow(
                                [f"{g}_{x}", g, 128, 140, 1 - score / 200, score]
                            )
    out = job._cellflow_summary(cfg, tmp_path, [])
    for g in cellflow.GROUPS:
        assert out["sampled"][f"e_{g}"] == pytest.approx(3)
        assert out["pop"][f"e_{g}"] == pytest.approx(33)
        assert out["pop"][f"r2_{g}"] == pytest.approx(1 - 33 / 200)


def test_biolord_averages_seeds_and_splits(tmp_path, monkeypatch):
    cfg = {"benchmark": "biolord", "runtime": {"exp_name": "mock"}}

    def parts(*args):
        for split in (1, 2):
            for seed in (None, 17, 43):
                scores = {m: float((seed or 0) + split) for m in biolord.METRICS}
                yield (
                    split,
                    seed,
                    scores,
                    [{"round": 0, "valid_de": 3, "scores": scores}],
                )

    monkeypatch.setattr(job, "_summary_rows", parts)
    result = job.summarize(cfg, tmp_path, None)
    assert set(result["pop"].values()) == {31.5}
    assert set(result["sampled"].values()) == {1.5}
