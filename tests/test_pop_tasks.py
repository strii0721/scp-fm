"""Both task configurations work from empty directories in either order."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from src.cli.eval_pop_fm import summarize
from src.cli.pop_checkpoint import training_key
from src.cli.preprocess import prepare
from src.cli.run_pop_fm_val import config, identity, job_id, paths, tasks, train_one
from src.data.pop_dataset import sample_pair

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
    assert len(jobs_a) == 18 and len(jobs_b) == 36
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
    assert {job[-1] for job in jobs_b} == {"pop", "raw"}
    k = training_key(a, jobs_a[0], "data")
    assert k == training_key(b, jobs_a[0], "data")
    assert k != training_key(a, jobs_a[0], "other")
    b["train"]["lr"] *= 2
    assert k != training_key(b, jobs_a[0], "data")


def test_independent_prefixes_both_pools():
    pools = (np.arange(180), np.arange(300, 520))
    short = sample_pair(pools, 128, 20, [12121, 0, 1, 0])
    long = sample_pair(pools, 128, 100, [12121, 0, 1, 0])
    np.testing.assert_array_equal(short, long[:, :20])
    assert all(len(np.unique(row)) == 128 for row in short.reshape(-1, 128))
    with pytest.raises(ValueError, match="overlap"):
        sample_pair((pools[0], pools[0]), 128, 20, [0])


def fixture_input(path):
    # A tiny, artificial table with two folds. No actual study or GPU inputs.
    with h5py.File(path, "w") as f:
        f["X"] = np.random.default_rng(1).integers(0, 10, size=(60, 7))
        f["var/gene_id"] = np.array([f"gene_{i}" for i in range(7)], dtype="S")
        labels = np.repeat(["non-targeting", "p1", "p2"], 20).astype("S")
        f["obs/gene"] = labels
        f["obs/gene_id"] = labels
        f["obs/cell_barcode"] = np.array([f"row{i}" for i in range(60)], dtype="S")
        f["obs/gem_group"] = np.full(60, b"g")


def mini_config(name, tmp_path):
    cfg, _ = load(name)
    cfg["runtime"]["output_root"] = str(tmp_path / "outputs")
    cfg.update(cells=4, cases=["A", "B1", "B2"], seeds=[11])
    cfg["preprocess"].update(
        output_root=str(tmp_path / "matrices"),
        target_min_cells=18,
        split_ratios=[0.2, 0.2, 0.3, 0.3],
        folds=2,
        datasets=[{"name": "testline", "raw_path": str(tmp_path / "toy.h5")}],
        expected_genes=7,
        expected_candidates=[3],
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
        num_centers=2, latent_dim=8, enc_hidden_dim=8, dec_model_dim=8, dec_layers=1, dec_heads=2
    )
    ev = cfg["evaluation"]
    ev.update(genes=4, components=2, directions=3, bootstrap=10, batch_size=2)
    if name == "exp_001":
        ev.update(sizes=[2, 4], repeats=3)
    else:
        ev.update(repeats=2, ode_steps=2)
    return cfg


@pytest.mark.parametrize("first", ["exp_001", "exp_002"])
def test_standalone_reports_from_empty_workspace(first, tmp_path):
    fixture_input(tmp_path / "toy.h5")
    second = "exp_001" if first == "exp_002" else "exp_002"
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
                assert "R" in history[-1]["monitor"]
                record = json.loads((dest / "fit.json").read_text())
                assert record["best_monitor"] == history[-1]["monitor"]
                if method == "pop":
                    with np.load(dest / "draws.npz") as data:
                        ids = {k: data[k][:, :2] for k in data.files}
                    if name == first:
                        saved[case] = (record, ids)
                    else:
                        assert saved[case][0] == record
                        for k, arr in ids.items():
                            np.testing.assert_array_equal(arr, saved[case][1][k])
        summarize(cfg, root)
        report = json.loads((root.parent / "summary/summary.json").read_text())
        if name == "exp_001":
            assert report["primary"]["metric"] == "R"
        else:
            assert "both_ok" in report["sw2"] and len(report["paired"]) == 4
        # Neither the next task nor the verifier can consult the first task's files.
        if name == first:
            root.parent.rename(tmp_path / "isolated")
        else:
            (dest / "scores.json").write_text("[]")
            with pytest.raises(ValueError, match="File changed"):
                summarize(cfg, root)
