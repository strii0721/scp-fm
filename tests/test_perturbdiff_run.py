"""Checks for paired reconstruction on the official HepG2 holdout."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli import exp_026 as job
from src.cli import reconstruction
from src.data.population_batches import PopulationBatches
from src.utils.config import load_config
from src.utils.io import atomic_json_save


def paired():
    a, b = (
        load_config(f"configs/experiments/exp_026{s}.yaml") for s in ("", "_mk_mmd")
    )
    assert b["variant"].pop("scdfm_mmd_scales") == [0.5, 1.0, 2.0, 4.0]
    assert a["runtime"].pop("exp_name") == "exp_026/mmd"
    assert b["runtime"].pop("exp_name") == "exp_026/mk_mmd"
    assert a == b
    a["runtime"]["exp_name"] = "exp_026/mmd"
    return a


def fixture():
    cfg = paired()
    data = SimpleNamespace(
        x=np.ones((350, 3), dtype=np.float32),
        test={"B": np.arange(7, 161), "A": np.arange(2, 7)},
        train={"k562::A": np.arange(161, 175)},
        valid={"C": np.arange(175, 190)},
        control=np.arange(190, 350),
        genes=np.array(["A", "B", "C"]),
        eval_genes=np.arange(3),
        fingerprint="demo",
        groups={"A": "hepg2", "B": "hepg2"},
    )
    return PopulationBatches(data, cfg, 1, data.train, data.valid), cfg


class Noise(torch.nn.Module):
    def forward(self, x, noise):
        return noise.abs()


def test_no_train_control_and_seeded_prefixes(tmp_path):
    pop, cfg = fixture()
    assert len(pop.inputs) == 10
    assert all(len(set(x["B"])) == 128 and len(x["A"]) == 5 for x in pop.inputs)
    assert pop.fit == ["k562::A"]
    reconstruction._plan(pop, cfg, tmp_path, "s")
    assert np.load(tmp_path / "validation.npy").shape == (12, 1, 128)
    a = job.generate(pop, Noise(), cfg, 17, 0, "cpu")
    b = reconstruction.reconstruct(Noise(), pop, cfg, 17, "cpu", 0)
    assert [len(v) for v in a.values()] == [128, 154]
    np.testing.assert_array_equal(np.stack([v[:128] for v in a.values()]), b)


def test_scoring_and_resume(tmp_path, monkeypatch):
    pop, cfg = fixture()
    cfg["evaluation"]["rounds"] = 2
    cfg["seeds"] = [17]
    shared = tmp_path / "sampled"
    dest = tmp_path / "split_1" / "runs" / "seed_17"
    dest.mkdir(parents=True)
    (dest / "best.pt").write_bytes(b"demo")
    atomic_json_save({"best_epoch": 1}, dest / "fit.json")
    calls = []

    def score(pop, pred, d, r, threads):
        d.mkdir(parents=True, exist_ok=True)
        for name in ("agg_results.csv", "results.csv", "coverage.json"):
            (d / name).write_text("demo")
        sizes = [len(v) for v in pred.values()] if pred is not None else []
        calls.append(sizes)
        return dict.fromkeys(job.METRICS, float(sum(sizes) + r))

    monkeypatch.setattr(job, "evaluate", score)
    job._rounds(pop, cfg, shared, "shared")
    identity = job.digest(["plan", 17])
    for _ in range(2):
        job._rounds(pop, cfg, dest, identity, 17, Noise(), "cpu")
    with np.load(dest / "round_00" / "reconstructed.npz") as f:
        assert f["offsets"].tolist() == [0, 128, 282]
        assert f["labels"].tolist() == ["A", "B"]
    assert calls == [[], [], [5, 154], [128, 128], [5, 154], [128, 128]]
    result = job._summary(cfg, tmp_path, shared, "shared", "plan")
    assert [result[k]["r2"] for k in ("sampled", "pop", "matched")] == [
        0.5,
        256.5,
        159.5,
    ]
    (dest / "round_00" / "matched" / "results.csv").write_text("changed")
    with pytest.raises(ValueError, match="Round changed"):
        job._summary(cfg, tmp_path, shared, "shared", "plan")
