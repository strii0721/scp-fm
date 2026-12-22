"""EXP_012 validation, checkpoint selection and independent monitor streams."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli import train_pop_ae
from src.cli.pop_checkpoint import checkpoint, training_key, verify_fit
from src.evaluation.pop_monitor import monitor
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def config():
    return load_config("configs/experiments/exp_012.yaml")


def validation_line():
    return SimpleNamespace(
        name="line",
        control="ctrl",
        valid={
            "ctrl": np.arange(64),
            "p": np.arange(64, 128),
            "q": np.arange(128, 192),
        },
    )


def test_monitor_gates_are_reproducible_and_do_not_change_gaussian_noise(tmp_path):
    line = validation_line()
    line.x = np.arange(384, dtype=np.float32).reshape(-1, 2)
    line.stats_path = tmp_path / "axes.npz"
    np.savez(
        line.stats_path, mean=np.zeros(2), components=np.eye(2), directions=np.eye(2)
    )
    data = SimpleNamespace(lines=[line], case_index=1)
    draws = []

    class Capture(torch.nn.Module):
        def encoder(self, x):
            return x.mean(1)

        def reconstruct_from_population(self, cells, *args, noise, gate_uniform=None):
            assert noise.shape == cells.shape
            draws.append((cells, noise, gate_uniform))
            return cells

    spec = config()["train"]["monitor"]
    base = load_config("configs/experiments/exp_002.yaml")["train"]["monitor"]
    for settings in (base, spec, spec, spec | {"gate_seed": spec["gate_seed"] + 1}):
        monitor(Capture(), data, settings, "cpu")
    assert draws[0][2] is None
    for cells, noise, uniform in draws[1:]:
        assert torch.equal(cells, draws[0][0]) and torch.equal(noise, draws[0][1])
        assert uniform.shape == noise.shape and ((uniform >= 0) & (uniform < 1)).all()
    assert torch.equal(draws[1][2], draws[2][2])
    assert not torch.equal(draws[1][2], draws[3][2])


class ValidationFixture:
    lines = (validation_line(),)
    data_id = "synthetic"
    epoch = 0

    def batch(self, split, size, rng):
        self.epoch += int(split == "train")
        return np.array([self.epoch], dtype=np.float32)


class SelectionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.zeros(3))

    def loss_components(self, x, generator):
        if self.training:
            return (self.coefficients - 1).square().unbind()
        # Velocity always improves. Adding gate loss favors epoch 2. Adding the
        # training-only penalty would incorrectly disqualify that same epoch.
        flow = 1 / x[0]
        gate = torch.where(x[0] == 2, 0.0, 1.0)
        orth = torch.where(x[0] == 2, 100.0, 0.0)
        return flow, gate, orth


def test_gate_loss_selects_checkpoint_and_drives_early_stop(tmp_path, monkeypatch):
    cfg = config()
    job = ("B1", 17, "pop")
    spec = cfg["train"]
    cfg["runtime"]["output_root"] = str(tmp_path)
    spec.update(
        steps_per_epoch=1,
        warmup_steps=0,
        min_epochs=3,
        epochs=10,
        lr_patience=1,
        early_stop_patience=3,
        validation_batches=1,
    )
    scores = {
        "generated_input_sw2": 1.0,
        "generated_holdout_sw2": 1.0,
        "observed_sw2": 1.0,
    }
    monkeypatch.setattr(
        train_pop_ae,
        "monitor",
        lambda *args: {**scores, "control": scores, "recall_at_1": 0.5},
    )
    model = SelectionModel()
    record = checkpoint(
        model, ValidationFixture(), cfg, job, tmp_path, torch.device("cpu"), "unit"
    )
    assert record["stop_reason"] == "early_stopping" and record["epochs_completed"] == 5
    assert record["best"]["epoch"] == 2 and record["best"]["validation"] == 0.5
    assert (model.coefficients > 0).all()
    history = json.loads((tmp_path / "history.json").read_text())
    assert history[0]["train_total"] == 2 + spec["lambda_orth"]
    assert history[-1]["lr"] < spec["lr"]
    for row in history:
        assert row["validation"] == row["validation_flow"] + row["validation_gate"]
        assert row["train"] == row["train_flow"] + row["train_gate"]
        assert (
            row["train_total"] == row["train"] + row["orthogonal"] * spec["lambda_orth"]
        )

    # Even a rehashed history cannot silently drop the validation gate term.
    history[0]["validation_gate"] = 0.0
    (tmp_path / "history.json").write_text(json.dumps(history))
    record["history_sha256"] = checksum(tmp_path / "history.json")
    (tmp_path / "fit.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid training history"):
        verify_fit(tmp_path, spec, record["key"])


def test_training_fingerprint_tracks_only_the_validation_gate_seed():
    cfg = config()
    job = ("B1", 17, "pop")
    key = training_key(cfg, job, "data")
    cfg["evaluation"]["gate_seed"] += 1
    assert key == training_key(cfg, job, "data")
    cfg["train"]["monitor"]["gate_seed"] += 1
    assert key != training_key(cfg, job, "data")
