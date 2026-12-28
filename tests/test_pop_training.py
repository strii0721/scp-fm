"""Validation-only training checks, using small CPU fixtures."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.pop_fm import pop_checkpoint, train_pop_ae
from src.cli.pop_fm.pop_checkpoint import checkpoint, verify_fit
from src.evaluation.pop_fm.pop_monitor import monitor, validation_pairs
from src.utils.config import load_config


def config():
    return load_config(Path(__file__).resolve().parents[1] / "configs/experiments/exp_001.yaml")


def test_registered_stopping_limits():
    spec = config()["train"]
    train_pop_ae.check_schedule(spec)

    def reason(losses):
        rows = [{"epoch": i, "validation": v} for i, v in enumerate(losses, 1)]
        return train_pop_ae.stop_reason(rows, spec)

    assert reason([1.0] * 29) is None
    assert reason([1.0] * 30) == "early_stopping"
    # Small cumulative gains count when they exceed the threshold vs. the reference.
    prefix = [1.0] * 20 + [0.9994, 0.9988]
    assert reason(prefix + [0.9988] * 19) is None
    assert reason(prefix + [0.9988] * 20) == "early_stopping"
    assert reason([0.99**i for i in range(200)]) == "max_epochs"
    with pytest.raises(ValueError, match="past its stopping point"):
        reason([1.0] * 31)


def test_validation_monitor_fixed_pairs_and_noise(tmp_path):
    spec = config()["train"]["monitor"]
    pool = np.arange(70)
    a, b = validation_pairs(pool, spec, [3])
    assert a.shape == (4, 32) and not np.intersect1d(a, b).size
    with pytest.raises(ValueError, match="Too few"):
        validation_pairs(pool[:63], spec, [3])

    x = np.full((230, 2), np.nan, dtype=np.float32)
    x[:210] = np.arange(420).reshape(-1, 2)
    stats = tmp_path / "stats.npz"
    np.savez(stats, mean=np.zeros(2), components=np.eye(2), directions=np.eye(2))
    # Only validation indices exist here. Any other expression rows are non-finite.
    line = SimpleNamespace(
        name="L",
        x=x,
        stats_path=stats,
        control="ctrl",
        valid={"ctrl": pool, "p": pool + 70, "q": pool + 140},
    )
    data = SimpleNamespace(case_index=1, lines=[line])
    noises = []

    class Identity(torch.nn.Module):
        def encoder(self, cells):
            return cells.mean(dim=1)

        def reconstruct_from_population(self, cells, *args, noise):
            noises.append(noise.clone())
            return cells

    model = Identity()
    result = monitor(model, data, spec, "cpu")
    assert result == monitor(model, data, spec, "cpu")
    torch.testing.assert_close(noises[0], noises[1])
    assert result["recall_at_1"] == 1
    assert result["generated_input_sw2"] == 0
    assert result["generated_holdout_sw2"] == result["observed_sw2"] > 0
    x[:210] = 0
    result = monitor(model, data, spec, "cpu")
    assert result["recall_at_1"] == 0.5


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def losses(self, cells, generator):
        loss = (self.weight - 1).square() if self.training else cells.mean()
        return loss, loss.new_zeros(())


class ToyData:
    data_id = "test"

    def __init__(self, start=0, interrupt=False):
        self.lines = [
            SimpleNamespace(
                name="L",
                control="ctrl",
                valid={"ctrl": np.arange(64), "p": np.arange(64, 128), "q": np.arange(128, 192)},
            )
        ]
        self.epoch = start
        self.interrupt = interrupt

    def batch(self, split, size, rng):
        if split == "train":
            self.epoch += 1
            if self.interrupt and self.epoch == 5:
                raise RuntimeError("simulated interruption")
        # Epoch 3 has the best raw MSE, but no improvement exceeds 0.1%.
        loss = 0.9998 if self.epoch == 3 else 1.0
        return np.array([loss], dtype=np.float32)


def toy_monitor(model, data, *args):
    # The model weight identifies the checkpoint independently of the current epoch.
    return {
        "recall_at_1": model.weight.item(),
        "generated_input_sw2": 0.2,
        "generated_holdout_sw2": 0.3,
        "observed_sw2": 0.4,
        "control": {"generated_input_sw2": 0.1, "generated_holdout_sw2": 0.2, "observed_sw2": 0.3},
    }


def toy_config():
    cfg = config()
    spec = cfg["train"]
    spec.update(
        epochs=12,
        min_epochs=4,
        steps_per_epoch=1,
        warmup_steps=2,
        validation_batches=1,
        checkpoint_every=4,
        early_stop_patience=4,
        lr_patience=2,
    )
    spec["monitor"]["every"] = 5
    return cfg


def test_scheduler_resume_and_early_stop(tmp_path, monkeypatch):
    cfg = toy_config()
    spec = cfg["train"]
    # Diagnostics can keep improving while the validation loss is flat.
    monkeypatch.setattr(train_pop_ae, "monitor", toy_monitor)

    def run(root, data, resume=False):
        root.mkdir(exist_ok=True)
        cfg["runtime"].update(output_root=str(root), resume=resume)
        model = ToyModel()
        record = checkpoint(model, data, cfg, ("A", 17, "pop"), root, torch.device("cpu"), "unit")
        rows = json.loads((root / "history.json").read_text())
        for row in rows:
            row.pop("seconds")
        return rows, record, model.weight.item()

    full, _, expected = run(tmp_path / "full", ToyData())
    path = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run(path, ToyData(interrupt=True))
    rows, record, weight = run(path, ToyData(start=4), resume=True)
    assert rows == full and weight == expected
    assert record["stop_reason"] == "early_stopping" and record["epochs_completed"] == 6
    assert record["best"]["epoch"] == 3
    assert record["best_monitor"]["recall_at_1"] == weight
    assert record["best_monitor"]["recall_at_1"] != rows[-1]["monitor"]["recall_at_1"]
    assert "monitor" not in record["best"]
    assert [r["epoch"] for r in rows if "monitor" in r] == [5, 6]
    assert [r["lr"] / spec["lr"] for r in rows] == pytest.approx([0.5, 1, 1, 1, 0.5, 0.5])
    assert [r["next_lr"] for r in rows[:-1]] == [r["lr"] for r in rows[1:]]
    # A truncated run must never be mistaken for a completed early stop.
    (path / "history.json").write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError, match="Invalid training history"):
        verify_fit(path, spec, record["key"])


@pytest.mark.parametrize("problem", ["ctrl", "p", "ode_method", "checkpoint_every"])
def test_invalid_settings_fail_before_training(tmp_path, problem):
    cfg = toy_config()
    data = ToyData()
    if problem == "ctrl":
        data.lines[0].valid["ctrl"] = np.arange(63)
    elif problem == "p":
        data.lines[0].valid["p"] = np.arange(64, 127)
    elif problem == "ode_method":
        cfg["train"]["monitor"]["ode_method"] = "huen"
    else:
        cfg["train"]["checkpoint_every"] = 0
    with pytest.raises(ValueError, match=problem):
        train_pop_ae.fit(ToyModel(), data, cfg, 17, tmp_path, torch.device("cpu"), "unit")
    assert data.epoch == 0


@pytest.mark.parametrize("stale_history", [True, False])
def test_completed_resume_restores_shared_history(tmp_path, monkeypatch, stale_history):
    cfg = toy_config()
    cfg["runtime"]["output_root"] = str(tmp_path)
    cfg["train"]["checkpoint_every"] = 10
    job = ("A", 17, "pop")

    def run(name, data, resume=False):
        cfg["runtime"].update(exp_name=name, resume=resume)
        dest = tmp_path / name
        dest.mkdir(exist_ok=True)
        return checkpoint(ToyModel(), data, cfg, job, dest, torch.device("cpu"), "unit")

    def incomplete_fit(*args):
        best, values = train_pop_ae.fit(*args)
        values.pop("observed_sw2")
        return best, values

    # Fail validation after the terminal snapshot but before publishing fit.json.
    monkeypatch.setattr(train_pop_ae, "monitor", toy_monitor)
    with monkeypatch.context() as patch:
        patch.setattr(pop_checkpoint, "fit", incomplete_fit)
        with pytest.raises(ValueError, match="Invalid training history"):
            run("exp_001", ToyData())
    (common,) = (tmp_path / ".pop_fm" / "models").iterdir()
    assert not (common / "fit.json").exists()
    snapshot = torch.load(common / "resume.pt", weights_only=True)
    assert len(snapshot["history"]) == 6
    if stale_history:
        # Another experiment restarts without --resume and fails before its first snapshot.
        with pytest.raises(RuntimeError, match="simulated interruption"):
            run("exp_002", ToyData(interrupt=True))
        assert len(json.loads((common / "history.json").read_text())) == 4
    else:
        (common / "history.json").unlink()

    data = ToyData()
    record = run("exp_002", data, resume=True)
    assert data.epoch == 0
    assert record["epochs_completed"] == 6 and record["best"]["epoch"] == 3
    assert record["best_monitor"]["recall_at_1"] == snapshot["best_state"]["weight"].item()
    assert json.loads((common / "history.json").read_text()) == snapshot["history"]
    assert not (common / "resume.pt").exists()
    assert run("exp_001", ToyData(), resume=True) == record


def test_verify_archived_training_code_without_reusing_it(monkeypatch):
    cfg = config()
    job = ("B1", 17, "pop")
    current = pop_checkpoint.training_key(cfg, job, "data")
    revision = "a" * 40

    def source_at_revision(cmd, cwd, **kwargs):
        assert cmd[:2] == ["git", "show"]
        commit, source = cmd[2].split(":")
        assert commit == revision
        return (cwd / source).read_bytes()

    monkeypatch.setattr(pop_checkpoint.subprocess, "check_output", source_at_revision)
    with pytest.raises(ValueError, match="full git revision"):
        pop_checkpoint.training_key(cfg, job, "data", archived_revision="HEAD")
    monkeypatch.setattr(pop_checkpoint, "code_id", lambda *files: "changed")
    assert pop_checkpoint.training_key(cfg, job, "data", archived_revision=revision) == current
    assert pop_checkpoint.training_key(cfg, job, "data") != current
    pop_checkpoint._recorded_code.cache_clear()
