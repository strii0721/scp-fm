"""End-to-end checks with small synthetic populations and a pinned real reference."""

import json
import shutil

import numpy as np
import pytest
from test_pop_tasks import fixture_input, load, mini_config

from src.cli.preprocess import prepare
from src.cli.run_pop_fm_val import identity, job_id, paths, train_one
from src.evaluation.paired_reconstruction import reference_archive, verify_pair
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import save_effective_config


def test_cvae_reconstruction_reuses_real_cells_but_trains_new_model(tmp_path):
    actual, jobs = load("exp_013")
    assert jobs == load("exp_002")[1]
    fixture_input(tmp_path / "toy.h5")
    base = mini_config("exp_002", tmp_path)
    cfg = mini_config("exp_013", tmp_path)
    cfg["train"]["monitor"]["ode_steps"] = None
    cfg["evaluation"]["ode_steps"] = None
    cfg["evaluation"]["reference"] = base["evaluation"]["reference"]
    job = ("B1", 11, "pop")
    name = job_id(job)

    def run(spec):
        dest = paths(spec)[0] / name
        dest.mkdir(parents=True)
        train_one(spec, job, dest, "test", identity(spec, job), None, device="cpu")
        return dest

    data_id = prepare(base)["data_id"]
    old = run(base)
    directory = old.parent.parent
    save_effective_config(base, directory / "config.yaml")
    widths = directory / "validation" / "B1" / "mmd_bandwidths.json"
    widths.parent.mkdir(parents=True)
    shutil.copyfile(old / widths.name, widths)
    audit = {
        "data_id": data_id,
        "mmd_scales": base["evaluation"]["mmd_scales"],
        "bandwidths": {"B1": checksum(widths)},
        "genes_per_metric": {"variance_mae": 7, "zero_mae": 7, "corr_rmse": 4},
        "runs": {
            name: {
                k: checksum(old / k)
                for k in ("scores.json", "references.npz", "draws.npz")
            }
        },
    }
    (directory / "audit.json").write_text(json.dumps(audit))
    cfg["evaluation"]["paired"] = {
        "directory": directory.name,
        "data": "exp_002/data",
        "audit_sha256": checksum(directory / "audit.json"),
    }
    assert prepare(cfg)["data_id"] == data_id
    new = run(cfg)
    assert checksum(old / "references.npz") == checksum(new / "references.npz")
    assert checksum(old / "best.pt") != checksum(new / "best.pt")
    rows = json.loads((new / "scores.json").read_text())
    assert len({r["generated_hash"] for r in rows}) == len(rows)
    for row in rows:
        assert row["generation_stream"][:3] == [
            actual["evaluation"]["generation_seed"],
            11,
            0,
        ]
    baseline = json.loads((old / "scores.json").read_text())
    assert all(
        x["noise_hash"] != y["noise_hash"] for x, y in zip(rows, baseline, strict=True)
    )
    rows[0]["draw_hash"] = "different"
    with (
        np.load(new / "draws.npz") as draws,
        pytest.raises(ValueError, match="draw_hash"),
    ):
        verify_pair(old, dict(draws), rows)
    with pytest.raises(ValueError, match="Mismatched"):
        reference_archive(cfg, "different")
