import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli import exp_019 as base
from src.cli import exp_019_full as full
from src.data.norman import NormanSplit
from src.utils.config import load_config


def test_full_input_rejects_single_kernel():
    cmd = [
        "bash",
        "tasks/exp_019.sh",
        "--full-input",
        "--loss",
        "mmd",
        "--stage",
        "run",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 2
    assert "requires --loss mk_mmd" in proc.stderr


def test_noise_is_paired_and_original_sampling_is_preserved():
    inputs = [{"a": np.arange(2), "b": np.arange(8, 10)} for _ in range(2)]
    data = SimpleNamespace(
        x=np.arange(24, dtype=np.float32).reshape(12, 2),
        test={"b": np.arange(8, 12), "a": np.arange(8)},
    )
    pop = SimpleNamespace(inputs=inputs, data=data, split=0)
    probe = full._full_population(pop)
    cfg = {"evaluation": {"seed": 12121}, "cells": 128}

    class NoiseModel(torch.nn.Module):
        def forward(self, x, noise):
            sizes.append(x.shape[1])
            return noise

    sizes = []
    model = NoiseModel()
    a = base.reconstruct(model, pop, cfg, 17, "cpu", 0)
    b = base.reconstruct(model, probe, cfg, 17, "cpu", 0)
    assert sizes == [2, 2, 8, 4]
    assert a.shape == (2, 128, 2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, base.reconstruct(model, probe, cfg, 17, "cpu", 1))


def test_shared_training_and_summary(tmp_path, monkeypatch):
    cfg = load_config("configs/experiments/exp_019_mk_mmd.yaml")
    cfg["seeds"] = [17]
    cfg["norman"]["splits"] = [0]
    cfg["evaluation"]["rounds"] = 2
    cfg["cells"] = 4
    cfg["model"].update(num_centers=2, latent_dim=8, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=8, hidden=16)
    cfg["train"].update(
        epochs=1, min_epochs=1, steps_per_epoch=1, warmup_steps=0, validation_batches=1
    )
    x = np.random.default_rng(21).random((800, 6), dtype=np.float32)
    train = {f"A+B{i}": np.arange(i * 5, i * 5 + 5) for i in range(88)}
    train["control"] = np.arange(440, 480)
    test = {f"C+D{i}": np.arange(480 + i * 8, 488 + i * 8) for i in range(37)}
    toy = NormanSplit(x, train, test, np.array([3, 1, 5]), "toy")
    monkeypatch.setattr(base, "load_split", lambda *a: toy)

    def evaluate(candidate, real, control, path, threads):
        assert len(candidate) == len(real) == 37
        assert all(v.shape == (4, 3) for v in candidate.values())
        assert all(v.shape == (8, 3) for v in real.values())
        assert control.shape == (40, 3)
        for name in ("agg_results.csv", "results.csv"):
            (path / name).write_text("synthetic")
        base.atomic_json_save({"total": 37, "valid": 37}, path / "coverage.json")
        return dict.fromkeys(
            base.METRICS,
            {"sampled": 0.1, "pop": 0.2, "single_batch": 0.3}[path.parent.name],
        )

    monkeypatch.setattr(base, "evaluate", evaluate)
    source, out = tmp_path / "old", tmp_path / "new"
    pop = base._load(cfg, 0)
    folder = source / "split_0"
    key = base._plan(pop, cfg, folder, "toy")
    stamp = {"signature": "toy", "plans": {"0": key}}
    sampled = folder / "sampled"
    record = base.evaluate_rounds(pop, cfg, sampled, base.digest([key, None]))
    base.atomic_json_save(record, sampled / "done.json")

    args = cfg, source, out, stamp, 0, 17, torch.device("cpu")
    full.run(*args, train_only=True)
    dest = out / "split_0/runs/seed_17"
    assert (dest / "best.pt").is_file() and not (dest / "pop").exists()
    monkeypatch.setattr(
        base, "fit", lambda *a, **kw: pytest.fail("Unexpected retraining")
    )
    full.run(*args)
    full.run(*args)
    scores = full.summarize(cfg, source, out, stamp)
    assert scores == {
        "sampled": dict.fromkeys(base.METRICS, 0.1),
        "pop": dict.fromkeys(base.METRICS, 0.2),
        "single_batch": dict.fromkeys(base.METRICS, 0.3),
    }
    with pytest.raises(ValueError, match="inconsistent"):
        (dest / "pop/round_00/results.csv").write_text("changed")
        full.summarize(cfg, source, out, stamp)
    (folder / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="Modified"):
        full.run(*args)
