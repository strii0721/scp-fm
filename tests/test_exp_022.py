"""The Adamson benchmark uses external validation labels and split-specific DE sets."""

import json

import numpy as np
import pytest
import torch

from src.cli import reconstruction as task
from src.data.adamson import AdamsonSplit
from src.data.population_batches import PopulationBatches
from src.evaluation.adamson import evaluate
from src.utils.config import load_config


@pytest.fixture
def data():
    rng = np.random.default_rng(22)
    return AdamsonSplit(
        x=rng.random((1024, 5), dtype=np.float32),
        train={"control": np.arange(256), "A": np.arange(256, 450)},
        valid={"V": np.arange(450, 700)},
        test={"Z": np.arange(866, 1024), "B": np.arange(700, 866)},
        eval_genes=np.array([[1, 3], [0, 4]]),
        fingerprint="synthetic",
    )


def test_design(data):
    single, multi = [
        load_config(f"configs/experiments/exp_022{s}.yaml") for s in ("", "_mk_mmd")
    ]
    assert single["adamson"]["splits"] == list(range(1, 6))
    assert single["train"]["validation_batch_size"] == 6
    assert single["train"]["batch_size"] == 8
    assert single["train"]["validation_batches"] == 12
    assert single["seeds"] == [17, 43, 89]
    assert single["evaluation"]["rounds"] == 10
    assert single["cells"] == 128
    assert multi["variant"].pop("scdfm_mmd_scales") == [0.5, 1, 2, 4]
    assert [cfg["runtime"].pop("exp_name") for cfg in (single, multi)] == [
        "exp_022/mmd",
        "exp_022/mk_mmd",
    ]
    assert single == multi
    pop = PopulationBatches(data, single, 1, data.train, data.valid)
    assert np.isin(pop.plan("fit", 3, 8, 1), np.arange(450)).all()
    valid = pop.plan("valid", 12, 1, 3)
    assert valid.shape == (12, 1, 128)
    assert np.isin(valid, data.valid["V"]).all()
    assert all(len(set(group[0])) == 128 for group in valid)


def test_average_of_condition_mses_on_each_conditions_own_genes(data, tmp_path):
    cfg = load_config("configs/experiments/exp_022.yaml")
    pop = PopulationBatches(data, cfg, 2, data.train, data.valid)
    data.x.fill(0)
    predictions = np.array(
        [[[10.0, 1.0, 10.0, 3.0, 10.0]], [[4.0, 10.0, 10.0, 10.0, 0.0]]]
    ).repeat(128, axis=1)
    # B -> (1+9)/2, Z -> (16+0)/2. Not a square root or cell-count weighted.
    assert evaluate(pop, predictions, tmp_path, 2.0, 0)["relative_mse_de"] == 3.25
    assert evaluate(pop, None, tmp_path, 2.0, 0)["relative_mse_de"] == 0
    with pytest.raises(ValueError):
        evaluate(pop, predictions, tmp_path, 0, 0)


@pytest.mark.parametrize("suffix", ["", "_mk_mmd"])
def test_tiny_end_to_end(data, tmp_path, monkeypatch, suffix):
    cfg = load_config(f"configs/experiments/exp_022{suffix}.yaml")
    cfg["runtime"]["dataset_root"] = str(tmp_path / "cache")
    cfg["seeds"] = [17]
    cfg["cells"] = 8
    cfg["adamson"]["splits"] = [2]
    cfg["evaluation"]["rounds"] = 2
    cfg["train"].update(
        validation_batch_size=1,
        validation_batches=2,
        min_epochs=1,
        epochs=1,
        steps_per_epoch=1,
        warmup_steps=0,
    )
    cfg["model"].update(num_centers=2, latent_dim=8, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=8, hidden=16)
    monkeypatch.setattr(task.adamson, "prepare", lambda *args: None)
    monkeypatch.setattr(task.adamson, "load_split", lambda *args: data)
    out = tmp_path / "out"
    task.prepare_all(cfg, out, "test")
    stamp = json.loads((out / "prepared.json").read_text())
    task.run_seed(cfg, out, stamp, 2, 17, torch.device("cpu"))
    result = task.summarize(cfg, out, stamp)
    val = np.load(out / "split_2/validation.npy")
    assert np.isin(val, data.valid["V"]).all()
    pred = np.load(out / "split_2/runs/seed_17/round_00/reconstructed.npz")
    assert pred["labels"].tolist() == ["B", "Z"]
    assert pred["expression"].shape == (2, 8, 5)
    for group in ["sampled", "pop"]:
        assert result[group]["relative_mse_de"] >= 0
    mse = [
        np.genfromtxt(
            out / f"split_2/sampled/round_{r:02}/results.csv",
            delimiter=",",
            skip_header=1,
        )[:, -1].mean()
        for r in range(2)
    ]
    assert result["sampled"]["relative_mse_de"] == pytest.approx(
        np.mean(mse) / cfg["evaluation"]["no_perturb_mse"][2]
    )
