"""Staging checks use only synthetic cells and random encoder weights."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from test_pop_tasks import fixture_input, mini_config

from src.cli.eval_pop_fm import expected_draws
from src.cli.preprocess import prepare
from src.cli.probe_inputs import load_encoder, prepare_inputs
from src.cli.probe_inputs import test_draws as read_draws
from src.nn.pop_encoder import PopulationEncoder
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import save_effective_config
from src.utils.io import atomic_json_save


@pytest.fixture
def inputs(tmp_path):
    fixture_input(tmp_path / "toy.h5")
    cfg = mini_config("exp_002", tmp_path)
    sources = ["exp_002", "exp_012", "exp_013"]
    manifest = prepare(cfg)
    root = Path(cfg["runtime"]["output_root"])
    base = root / "exp_002"
    audit = {
        "data_id": manifest["data_id"],
        "genes_per_metric": {"corr_rmse": 4},
        "runs": {},
    }
    for source in sources:
        dest = root / source
        if dest != base:
            shutil.copytree(base / "data", dest / "data")
            cfg["runtime"]["exp_name"] = source
            save_effective_config(cfg, dest / "data/config.yaml")
        records = []
        for case in cfg["cases"]:
            name = f"{case}_pop_11"
            run = dest / "runs" / name
            run.mkdir(parents=True)
            encoder = PopulationEncoder(7, 2, 8, 8)
            weights = {"encoder." + k: v for k, v in encoder.state_dict().items()}
            weights["decoder.ignore"] = torch.ones(1)
            torch.save(weights, run / "best.pt")
            best = {"epoch": 1, "validation": 0.3}
            atomic_json_save([best], run / "history.json")
            fit = {
                "best": best,
                "history_sha256": checksum(run / "history.json"),
                "weights_sha256": checksum(run / "best.pt"),
                "revision": "fixture",
            }
            atomic_json_save(fit, run / "fit.json")
            record = {
                "job": [case, 11, "pop"],
                "data_id": manifest["data_id"],
                "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
                "fit": fit,
            }
            records.append(record)
            atomic_json_save(record, run / "done.json")
            reference = base / "refine" / "runs" / name / "draws.npz"
            if dest == base:
                reference.parent.mkdir(parents=True)
                expected = expected_draws(cfg, base / "data", manifest, case)
                np.savez(reference, **{k: r[3] for k, r in expected.items()})
                audit["runs"][name] = {
                    "source": checksum(run / "done.json"),
                    "draws.npz": checksum(reference),
                }
            else:
                shutil.copyfile(reference, run / "draws.npz")
        atomic_json_save(records, dest / "summary/training.json")
    atomic_json_save(audit, base / "refine/audit.json")
    cfg["runtime"]["exp_name"] = "exp_014"
    cfg.update(
        sources=sources,
        probe={
            "data_id": manifest["data_id"],
            "reference_audit_sha256": checksum(base / "refine/audit.json"),
        },
    )
    return cfg, root


def test_staging_is_independent_and_only_freezes_encoders(inputs):
    cfg, root = inputs
    data = root / "exp_014/data"
    first = prepare_inputs(cfg)
    for source in cfg["sources"]:
        (root / source).rename(root / (source + "_offline"))
    assert prepare_inputs(cfg) == first
    assert len(list(data.glob("encoders/*/*.pt"))) == 9
    before = torch.random.get_rng_state()
    model = load_encoder(cfg, "B1", 11, "exp_012")
    assert torch.equal(before, torch.random.get_rng_state())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    saved = torch.load(
        root / "exp_012_offline/runs/B1_pop_11/best.pt", weights_only=True
    )
    assert set(model.state_dict()) == {k[8:] for k in saved if k.startswith("encoder.")}
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved["encoder." + key])
    paired = read_draws(cfg, "B1", 11)
    assert len(paired) == 2 and all(t.shape == (2, 2, 4) for t in paired.values())


@pytest.mark.parametrize(
    "relative",
    [
        "exp_012/runs/B1_pop_11/best.pt",
        "exp_013/data/testline/B1.npz",
        "exp_002/refine/runs/B1_pop_11/draws.npz",
        "exp_013/runs/B1_pop_11/draws.npz",
    ],
)
def test_changed_source_rejected_before_publication(inputs, relative):
    cfg, root = inputs
    (root / relative).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Checksum"):
        prepare_inputs(cfg)
    assert not (root / "exp_014/data").exists()


def test_staged_files_and_protocol_are_pinned(inputs):
    cfg, root = inputs
    prepare_inputs(cfg)
    data = root / "exp_014/data"
    (data / "encoders/exp_013/B1_pop_11.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Checksum"):
        load_encoder(cfg, "B1", 11, "exp_013")
    (data / "draws/B1_pop_11.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Checksum"):
        read_draws(cfg, "B1", 11)
    cfg["evaluation"]["repeats"] += 1
    with pytest.raises(ValueError, match="settings"):
        prepare_inputs(cfg)


def test_rejects_reordered_draws_even_when_archive_is_rehashed(inputs):
    cfg, root = inputs
    base = root / "exp_002/refine"
    path = base / "runs/B1_pop_11/draws.npz"
    with np.load(path) as f:
        draws = dict(f)
    np.savez(path, **{k: v[:, ::-1] for k, v in draws.items()})
    audit = json.loads((base / "audit.json").read_text())
    audit["runs"]["B1_pop_11"]["draws.npz"] = checksum(path)
    atomic_json_save(audit, base / "audit.json")
    cfg["probe"]["reference_audit_sha256"] = checksum(base / "audit.json")
    with pytest.raises(ValueError, match="test draws"):
        prepare_inputs(cfg)


@pytest.mark.parametrize(
    "dev",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_matched_training_reports_are_reproducible(inputs, dev, monkeypatch):
    from src.cli.run_probe import fingerprint, job_name, jobs, report, run_one

    cfg, root = inputs
    cfg["probe"].update(hidden_dim=8, chunk_size=16)
    dest = root / "exp_014"
    manifest = prepare_inputs(cfg)
    signature = fingerprint(cfg, dest)
    for job in jobs(cfg):
        folder = dest / "runs" / job_name(job)
        run_one(cfg, job, manifest, folder, torch.device(dev), "test", signature)
    rows = report(cfg, manifest, False)
    assert [r["source"] for r in rows] == cfg["sources"]
    assert report(cfg, manifest, True) == rows

    def forbidden(*args, **kwargs):
        pytest.fail("An encoder was loaded for the pseudobulk control")

    monkeypatch.setattr("src.cli.probe_inputs.load_encoder", forbidden)
    for job in jobs(cfg):
        folder = dest / "pseudobulk/runs" / job_name(job)
        run_one(
            cfg,
            job,
            manifest,
            folder,
            torch.device(dev),
            "test",
            signature,
            pseudobulk=True,
        )
    combined = report(cfg, manifest, False, pseudobulk=True)
    assert combined[:-1] == rows and combined[-1]["source"] == "pseudobulk"
    assert report(cfg, manifest, True) == combined
    assert (dest / "summary/paired_draws.csv").is_file()
    (dest / "summary/metrics.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed summary"):
        report(cfg, manifest, True)

    # A valid file checksum alone does not prove the training batches match.
    path = folder / "pseudobulk/history.json"
    history = json.loads(path.read_text())
    history[0]["draw_sha256"] = "different"
    atomic_json_save(history, path)
    record = json.loads((folder / "done.json").read_text())
    record["files"]["pseudobulk/history.json"] = checksum(path)
    atomic_json_save(record, folder / "done.json")
    with pytest.raises(ValueError, match="Unpaired training data"):
        report(cfg, manifest, False)


def test_original_archive_checks_config_and_does_not_validate_controls(inputs):
    from src.cli.run_probe import compatible, fingerprint

    cfg, root = inputs
    prepare_inputs(cfg)
    dest = root / "exp_014"
    cfg["population_archive"] = {"code_sha256": "original", "revision": "old"}
    record = {"fingerprint": fingerprint(cfg, dest, archived=True), "revision": "old"}
    signature = fingerprint(cfg, dest)
    assert compatible(cfg, dest, record, signature, False)
    assert not compatible(cfg, dest, record, signature, True)
    cfg["train"]["lr"] *= 2
    assert not compatible(cfg, dest, record, signature, False)
