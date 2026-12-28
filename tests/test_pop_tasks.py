"""Each task works independently and can reuse a verified compatible fit."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts.verify_pop_results import verify_checkpoints
from src.cli.pop_fm.eval_pop_fm import summarize
from src.cli.pop_fm.pop_checkpoint import training_key
from src.cli.pop_fm.run_pop_fm_val import (
    artifacts,
    config,
    identity,
    job_id,
    paths,
    tasks,
    train_one,
)
from src.data.pop_fm.pop_dataset import sample_pair, sampling_plan
from src.preprocess.pop_fm.cache import prepare

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    args = SimpleNamespace(
        config=ROOT / f"configs/experiments/{name}.yaml",
        seed=None,
        cache=None,
        resume=False,
        case=None,
        method=None,
    )
    cfg = config(args)
    return cfg, tasks(cfg, args)


def test_official_settings():
    a, jobs_a = load("exp_001")
    b, jobs_b = load("exp_002")
    d, jobs_d = load("exp_003")
    e, jobs_e = load("exp_004")
    assert list(map(len, [jobs_a, jobs_b, jobs_d, jobs_e])) == [15, 15, 30, 30]
    assert len(set(jobs_a + jobs_b + jobs_d + jobs_e)) == 45
    assert a["evaluation"]["permutations"] == 9999
    assert b["evaluation"]["reference"]["repeats"] == 1000
    assert b["evaluation"]["reference"]["quantile"] == 0.95
    assert all(x["cases"] == [f"B{i}" for i in range(1, 6)] for x in (a, b, d, e))
    assert all(x["model"] == a["model"] and x["train"] == a["train"] for x in (b, d, e))
    assert d["methods"] == ["pop", "raw"]
    assert e["methods"] == ["pop", "nonlinear"]
    assert a["train"] == b["train"]
    train = a["train"]
    assert train["epochs"] * train["steps_per_epoch"] == 50000
    assert (train["min_epochs"], train["early_stop_patience"]) == (30, 20)
    assert train["min_relative_improvement"] == 0.001
    assert train["monitor"]["every"] == 5
    assert set(jobs_a) == {job for job in jobs_b if job[-1] == "pop"}
    assert a["evaluation"]["sizes"] == [16, 32, 64, 128]
    assert a["evaluation"]["repeats"] == 100 and b["evaluation"]["repeats"] == 20
    assert a["evaluation"]["seed"] == b["evaluation"]["seed"]
    assert {job[-1] for job in jobs_b} == {"pop"}
    k = training_key(a, jobs_a[0], "data")
    assert k == training_key(b, jobs_a[0], "data")
    assert k != training_key(a, jobs_a[0], "other")
    b["train"]["lr"] *= 2
    assert k != training_key(b, jobs_a[0], "data")


def test_mmd_bandwidths_are_saved_only_when_selected():
    cfg, _ = load("exp_002")
    assert "mmd_bandwidths.json" in artifacts(cfg)
    cfg["evaluation"]["metrics"] = ["mean_l2"]
    assert "mmd_bandwidths.json" not in artifacts(cfg)
    cfg["evaluation"]["metrics"] = ["mmd2"]
    assert "mmd_bandwidths.json" in artifacts(cfg)


def test_independent_prefixes_both_pools():
    pools = (np.arange(180), np.arange(300, 520))
    short = sample_pair(pools, 128, 20, [12121, 0, 1, 0])
    long = sample_pair(pools, 128, 100, [12121, 0, 1, 0])
    np.testing.assert_array_equal(short, long[:, :20])
    assert all(len(np.unique(row)) == 128 for row in short.reshape(-1, 128))
    with pytest.raises(ValueError, match="overlap"):
        sample_pair((pools[0], pools[0]), 128, 20, [0])


@pytest.mark.parametrize("task", ["latent", "reconstruction", "comparison"])
def test_only_knockdowns_keep_registered_random_streams(task):
    pools = (np.arange(10), np.arange(10, 20))
    lines = [
        SimpleNamespace(test={"a": pools, "ctrl": None, "z": pools}),
        SimpleNamespace(test={"z": pools}),
    ]
    cfg = {
        "preprocess": {"control_label": "ctrl"},
        "cells": 4,
        "evaluation": {"task": task, "seed": 23, "repeats": 2},
    }
    data = SimpleNamespace(case_index=0, lines=lines)
    plan = list(sampling_plan(data, cfg))
    assert [(i, name) for i, _, name, _, _ in plan] == [(0, "a"), (2, "z"), (4, "z")]
    for (_, _, _, key, ids), (li, j) in zip(plan, [(0, 0), (0, 2), (1, 1)], strict=True):
        assert key == f"line{li}_condition{j}"
        np.testing.assert_array_equal(ids, sample_pair(pools, 4, 2, [23, 0, li, j]))


def fixture_input(path):
    # A tiny, artificial table with three folds. No actual study or GPU inputs.
    with h5py.File(path, "w") as f:
        f["X"] = np.random.default_rng(1).integers(0, 10, size=(160, 7))
        f["var/gene_id"] = np.array([f"gene_{i}" for i in range(7)], dtype="S")
        labels = np.repeat(
            ["non-targeting", "p1", "p2", "p3", "p4", "p5", "p6"], [40] + [20] * 6
        ).astype("S")
        f["obs/gene"] = labels
        f["obs/gene_id"] = labels
        f["obs/cell_barcode"] = np.array([f"row{i}" for i in range(160)], dtype="S")
        f["obs/gem_group"] = np.full(160, b"g")


def mini_config(name, tmp_path):
    cfg, _ = load(name)
    cfg["runtime"]["output_root"] = str(tmp_path / "outputs")
    cfg.update(cells=4, cases=["B1", "B2", "B3"], seeds=[11])
    cfg["preprocess"].update(
        output_root=str(tmp_path / "matrices"),
        train_min_cells=4,
        target_min_cells=18,
        split_ratios=[0.2, 0.2, 0.3, 0.3],
        folds=3,
        datasets=[{"name": "testline", "raw_path": str(tmp_path / "toy.h5")}],
        expected_genes=7,
        expected_targets=6,
        expected_training=[2, 2, 2],
        expected_folds=[[2], [2], [2]],
        targets_per_fold=2,
    )
    cfg["train"].update(
        epochs=1,
        min_epochs=1,
        warmup_steps=0,
        steps_per_epoch=1,
        validation_batches=1,
        batch_size=2,
    )
    cfg["train"]["monitor"].update(cells=2, repeats=2, ode_steps=2)
    cfg["model"].update(
        num_centers=2,
        nonlinear_hidden_dim=5,
        latent_dim=8,
        enc_hidden_dim=8,
        dec_model_dim=8,
        dec_layers=1,
        dec_heads=2,
    )
    ev = cfg["evaluation"]
    ev.update(genes=4, components=2, directions=3, bootstrap=10, batch_size=2)
    if name == "exp_001":
        ev.update(sizes=[2, 4], repeats=3, permutations=99)
    else:
        ev.update(repeats=2, ode_steps=2)
    if name == "exp_002":
        ev["reference"].update(repeats=10, batch_size=3)
    return cfg


def check_reconstruction_metrics(report, directory):
    expected = {
        "sw2",
        "w2",
        "centered_w2",
        "mmd2",
        "centered_sw2",
        "mean_l2",
        "variance_mae",
        "zero_mae",
        "corr_rmse",
    }
    assert set(report["metrics"]) == expected
    assert report["sw2"] == report["metrics"]["sw2"]
    with (directory / "metrics.csv").open() as f:
        names = [r["metric"] for r in csv.DictReader(f)]
    assert sorted(names) == sorted(expected)
    with (directory / "metric_references.csv").open() as f:
        refs = list(csv.DictReader(f))
    assert {"metric", "replicate", "holdout", "t_real"} <= refs[0].keys()
    assert "input" not in refs[0]
    assert len(refs) == len(expected) * 10
    for name, score in report["metrics"].items():
        draws = [r for r in refs if r["metric"] == name]
        assert len(draws) == len({r["replicate"] for r in draws}) == score["repeats"] == 10
        assert score["quantile"] == 0.95 and score["rank"] == 10
        assert "input" not in score
        assert score["t_model"] == score["holdout"]
        for r in draws:
            assert float(r["t_real"]) == float(r["holdout"])
        values = sorted(float(r["t_real"]) for r in draws)
        assert score["tau"] == pytest.approx(values[score["rank"] - 1])
        assert np.isfinite([score["tau"], score["t_model"]]).all()
        if name != "mmd2":
            assert min(score["tau"], score["t_model"]) >= 0
        assert score["supported"] is (score["t_model"] <= score["tau"])


@pytest.mark.parametrize("first", ["exp_001", "exp_002", "exp_003", "exp_004"])
def test_standalone_reports_from_empty_workspace(first, tmp_path):
    fixture_input(tmp_path / "toy.h5")
    second = "exp_002" if first == "exp_001" else "exp_001"
    saved = {}
    for name in (first, second):
        cfg = mini_config(name, tmp_path)
        prepare(cfg)
        root = paths(cfg)[0]
        for case in cfg["cases"]:
            for method in cfg["methods"]:
                job = (case, 11, method)
                dest = root / job_id(job)
                dest.mkdir(parents=True)
                train_one(cfg, job, dest, "test", identity(cfg, job), None, device="cpu")
                history = json.loads((dest / "history.json").read_text())
                assert history[-1]["stop_reason"] == "max_epochs"
                assert "generated_holdout_sw2" in history[-1]["monitor"]
                assert "recall_at_1" in history[-1]["monitor"]
                assert "control" in history[-1]["monitor"]
                record = json.loads((dest / "fit.json").read_text())
                assert record["best_monitor"] == history[-1]["monitor"]
                if method == "pop":
                    with np.load(dest / "draws.npz") as data:
                        ids = {k: data[k][:, :2] for k in data.files}
                    if name == first:
                        saved[case] = (record, ids)
                    else:
                        assert saved[case][0] == record
                        assert ids.keys() == saved[case][1].keys()
                        for k, arr in ids.items():
                            np.testing.assert_array_equal(arr, saved[case][1][k])
        verify_checkpoints(root.parent)
        summarize(cfg, root)
        report = json.loads((root.parent / "summary/summary.json").read_text())
        assert "controls" not in report
        assert "non-targeting" not in (root.parent / "summary/draws.csv").read_text()
        if name == "exp_001":
            assert report["test"]["cells"] == 4 and len(report["overall"]) == 2
            assert report["records"] == 36
            assert all(entry["chance"] == 0.5 for entry in report["overall"])
        elif name == "exp_002":
            check_reconstruction_metrics(report, root.parent / "summary")
            assert report["conditions"] == 6
            assert report["records"] == 12 and "paired" not in report
        else:
            assert "sw2" not in report and len(report["paired"]) == 4
            assert report["baseline"] == cfg["methods"][1]
            assert report["records"] == 12 and len(report["overall"]) == 1
        # Neither the next task nor the verifier can consult the first task's files.
        if name == first:
            root.parent.rename(tmp_path / "isolated")
        else:
            (dest / "scores.json").write_text("[]")
            with pytest.raises(ValueError, match="File changed"):
                summarize(cfg, root)
