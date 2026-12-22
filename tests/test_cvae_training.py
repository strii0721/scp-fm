"""Synthetic CVAE validation and checkpoint tests independent of the study data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_pop_training import ToyData, ToyModel, toy_config, toy_monitor

from src.cli import pop_checkpoint, train_pop_ae
from src.evaluation.pop_monitor import monitor


def _config():
    cfg = toy_config()
    cfg["model"]["decoder"] = "cvae"
    cfg["train"]["objective"] = "elbo"
    cfg["train"]["monitor"].update(
        ode_steps=None, ode_method=None, generation_seed=13017
    )
    return cfg


def test_negative_elbo_scheduling_and_selection(tmp_path, monkeypatch):
    cfg = _config()
    spec = cfg["train"]
    cfg["runtime"]["output_root"] = str(tmp_path)
    monkeypatch.setattr(train_pop_ae, "monitor", toy_monitor)
    validation_draws = []

    class Model(ToyModel):
        def loss_components(self, cells, generator):
            rec, _ = self.losses(cells, generator)
            if not self.training:
                validation_draws.append(torch.randn(8, generator=generator))
                rec = rec - 2.25
            return rec, rec.new_tensor(0.25), rec.new_tensor(2.0)

    record = pop_checkpoint.checkpoint(
        Model(),
        ToyData(),
        cfg,
        ("B1", 17, "pop"),
        tmp_path,
        torch.device("cpu"),
        "unit",
    )
    rows = json.loads((tmp_path / "history.json").read_text())
    assert len(rows) == 6 and record["stop_reason"] == "early_stopping"
    assert record["best"]["epoch"] == 3
    assert [r["lr"] / spec["lr"] for r in rows] == pytest.approx(
        [0.5, 1, 1, 1, 0.5, 0.5]
    )
    assert len(validation_draws) == 6
    assert all(torch.equal(v, validation_draws[0]) for v in validation_draws)
    for row in rows:
        assert row["validation"] == row["validation_nll"] + row["validation_kl"] < 0
        assert row["train"] == row["train_nll"] + row["train_kl"]
        assert row["train_total"] == row["train"] + spec["lambda_orth"] * 2
    rows[0]["validation_kl"] += 1
    path = tmp_path / "history.json"
    path.write_text(json.dumps(rows))
    record["history_sha256"] = pop_checkpoint.checksum(path)
    (tmp_path / "fit.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid training history"):
        pop_checkpoint.verify_fit(tmp_path, spec, record["key"])


def test_elbo_monitor_uses_independent_prior_and_sampling_streams(tmp_path):
    spec = _config()["train"]["monitor"]
    spec.update(cells=2, repeats=2)
    recorded = []

    class Model(torch.nn.Module):
        decoder = SimpleNamespace(model_dim=3)

        def encoder(self, cells):
            return cells.mean(dim=1)

        def reconstruct_from_population(self, x, n, *, noise, detection_rng, gamma_rng):
            assert noise.shape == (*x.shape[:2], self.decoder.model_dim)
            recorded.append(
                (noise.clone(), detection_rng.random(32), gamma_rng.random(32))
            )
            return x

    path = tmp_path / "stats.npz"
    np.savez(path, mean=np.zeros(2), components=np.eye(2), directions=np.eye(2))
    line = SimpleNamespace(
        name="L",
        x=np.arange(36, dtype=np.float32).reshape(-1, 2),
        control="ctrl",
        stats_path=path,
        valid={"ctrl": np.arange(6), "p": np.arange(6, 12), "q": np.arange(12, 18)},
    )
    data = SimpleNamespace(case_index=1, lines=[line])
    result = monitor(Model(), data, spec, "cpu")
    assert result == monitor(Model(), data, spec, "cpu")
    data.case_index += 1
    monitor(Model(), data, spec, "cpu")
    for first, repeat, other in zip(*recorded, strict=True):
        np.testing.assert_array_equal(first, repeat)
        assert not np.array_equal(first, other)
    assert not np.array_equal(recorded[0][1], recorded[0][2])


def test_cvae_signature_includes_decoder_and_excludes_test_seeds(monkeypatch):
    cfg = _config()

    def files(*names):
        assert "nn/pop_cvae.py" in names
        return "verified"

    monkeypatch.setattr(pop_checkpoint, "code_id", files)

    def key():
        return pop_checkpoint.training_key(cfg, ("B1", 17, "pop"), "data")

    original = key()
    cfg["evaluation"]["generation_seed"] = 123
    assert key() == original
    cfg["train"]["monitor"]["generation_seed"] += 1
    assert key() != original


@pytest.mark.parametrize(
    "field,value", [("ode_method", "heun"), ("ode_steps", 30), ("generation_seed", -1)]
)
def test_cvae_rejects_solver_and_invalid_seed(field, value):
    spec = _config()["train"]
    spec["monitor"][field] = value
    with pytest.raises(ValueError):
        train_pop_ae.check_schedule(spec)
