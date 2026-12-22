"""Exercise the frozen encoder and offline verification paths with a tiny fixture."""

from pathlib import Path

import pytest
from test_pop_tasks import fixture_input, mini_config

from src.cli.eval_pop_fm import summarize
from src.cli.preprocess import prepare
from src.cli.refine_001 import evaluate, protocol
from src.cli.run_pop_fm_val import identity, job_id, paths, train_one
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def test_registered_protocol():
    base = Path("configs/experiments")
    cfg = load_config(base / "exp_001_refine.yaml")
    assert protocol(cfg) == protocol(load_config(base / "exp_001.yaml"))
    assert cfg["evaluation"]["permutations"] == 9999
    assert cfg["evaluation"]["bootstrap"] == 2000


def test_replay_and_verify(tmp_path):
    fixture_input(tmp_path / "toy.h5")
    cfg = mini_config("exp_001", tmp_path)
    manifest = prepare(cfg)
    runs = paths(cfg)[0]
    for case in cfg["cases"]:
        job = (case, 11, "pop")
        dest = runs / job_id(job)
        dest.mkdir(parents=True)
        train_one(cfg, job, dest, "test", identity(cfg, job), None, device="cpu")
    original = summarize(cfg, runs)
    hashes = {p: checksum(p) for p in runs.rglob("*") if p.is_file()}
    cfg["refine"] = {"data_id": manifest["data_id"]}
    assert evaluate(cfg, "cpu") == original
    assert all(checksum(p) == h for p, h in hashes.items())
    cfg["preprocess"]["output_root"] = str(tmp_path / "missing")
    assert evaluate(cfg) == original
    replay = runs.parent / "refine"
    (replay / "summary/overall.csv").write_text("altered")
    with pytest.raises(ValueError, match="Report mismatch"):
        evaluate(cfg)
    (dest / "draws.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source run changed"):
        evaluate(cfg)
