"""Verified, decoder-free inputs for the frozen encoder correlation experiment."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.cli.eval_pop_fm import expected_draws
from src.cli.preprocess import data_settings, digest, exclusive, read_manifest
from src.cli.run_pop_fm_val import job_id
from src.nn.pop_encoder import PopulationEncoder
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config
from src.utils.io import atomic_json_save


def _directory(cfg):
    rt = cfg["runtime"]
    return Path(rt["output_root"]) / rt["exp_name"] / "data"


def _encoder_options(cfg):
    m = cfg["model"]
    return {
        "gene_dim": cfg["preprocess"]["expected_genes"],
        "num_centers": m["num_centers"],
        "latent_dim": m["latent_dim"],
        "hidden_dim": m["enc_hidden_dim"],
        "num_mlp_layers": m["enc_layers"],
        "use_fourier_features": m["use_fourier_features"],
        "fourier_dim": m["fourier_dim"],
        "fourier_sigma": m["fourier_sigma"],
        "normalize_keys": m["normalize_keys"],
    }


def _protocol(cfg):
    return {
        "options": _encoder_options(cfg),
        "settings": digest(data_settings(cfg)),
        "sources": cfg["sources"],
        "seeds": cfg["seeds"],
        "draws": {k: cfg["evaluation"][k] for k in ("seed", "repeats")},
        "data_id": cfg["probe"]["data_id"],
        "reference_audit_sha256": cfg["probe"]["reference_audit_sha256"],
    }


def _checked(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def _check_data(cfg, folder):
    manifest = read_manifest(folder)
    genes = cfg["preprocess"]["expected_genes"]
    selected_count = cfg["evaluation"]["genes"]
    if (
        manifest["data_id"] != cfg["probe"]["data_id"]
        or manifest["cases"] != cfg["cases"]
        or len(manifest["genes"]) != genes
    ):
        raise ValueError(f"Wrong partition or gene order in {folder}")
    for line in manifest["datasets"]:
        path = folder / line["name"]
        _checked(path / "rows.npz", line["row_hash"])
        for case in cfg["cases"]:
            stats = _checked(path / f"{case}.npz", line["statistics"][case]["sha256"])
            with np.load(stats) as archive:
                variance = archive["variance"]
                selected = archive["selected"]
            if (
                variance.shape != (genes,)
                or not np.isfinite(variance).all()
                or selected.dtype.kind not in "iu"
                or selected.shape != (selected_count,)
                or not np.array_equal(
                    selected, np.argsort(-variance, kind="stable")[:selected_count]
                )
            ):
                raise ValueError(f"Wrong high-variance gene list in {stats}")
    return manifest


def _encoder(cfg, state):
    # Meta initialization never allocates or randomly initializes a decoder or encoder.
    with torch.device("meta"):
        encoder = PopulationEncoder(**_encoder_options(cfg))
    encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.requires_grad_(False).eval()


def _extract(cfg, run, done, dest):
    fit = done["fit"]
    if json.loads((run / "fit.json").read_text()) != fit:
        raise ValueError(f"Checkpoint metadata changed in {run}")
    history = json.loads(
        _checked(run / "history.json", fit["history_sha256"]).read_text()
    )
    if min(history, key=lambda row: row["validation"]) != fit["best"]:
        raise ValueError(f"Incorrect checkpoint selection in {run}")
    weights = _checked(run / "best.pt", fit["weights_sha256"])
    state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    frozen = {
        k.removeprefix("encoder."): v
        for k, v in state.items()
        if k.startswith("encoder.")
    }
    encoder = _encoder(cfg, frozen)
    if sum(p.numel() for p in encoder.parameters()) != done["encoder_parameters"]:
        raise ValueError(f"Wrong encoder size in {run}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    torch.save(encoder.state_dict(), dest)
    return {
        "source_sha256": checksum(run / "done.json"),
        "weights_sha256": fit["weights_sha256"],
        "epoch": fit["best"]["epoch"],
        "revision": fit["revision"],
        "encoder_sha256": checksum(dest),
    }


def _stage(cfg, folder):
    output = Path(cfg["runtime"]["output_root"])
    baseline = output / "exp_002"
    reference = baseline / "refine"
    pinned = _checked(reference / "audit.json", cfg["probe"]["reference_audit_sha256"])
    audit = json.loads(pinned.read_text())
    shutil.copytree(baseline / "data", folder)
    manifest = _check_data(cfg, folder)
    jobs = {
        job_id((case, seed, "pop")): (case, seed, "pop")
        for case in cfg["cases"]
        for seed in cfg["seeds"]
    }
    if (
        audit["data_id"] != manifest["data_id"]
        or audit["genes_per_metric"]["corr_rmse"] != cfg["evaluation"]["genes"]
        or audit["runs"].keys() != jobs.keys()
    ):
        raise ValueError("Inconsistent EXP_002 reference archive")
    index = {"protocol": _protocol(cfg), "encoders": {}, "draws": {}}
    (folder / "draws").mkdir()
    for case in cfg["cases"]:
        expected = expected_draws(cfg, folder, manifest, case)
        for seed in cfg["seeds"]:
            name = job_id((case, seed, "pop"))
            draws = folder / "draws" / f"{name}.npz"
            shutil.copyfile(reference / "runs" / name / "draws.npz", draws)
            index["draws"][name] = audit["runs"][name]["draws.npz"]
            with np.load(_checked(draws, index["draws"][name])) as stored:
                if set(stored.files) != expected.keys() or any(
                    not np.array_equal(stored[k], entry[3])
                    for k, entry in expected.items()
                ):
                    raise ValueError(f"Changed EXP_002 test draws for {name}")
    for source in cfg["sources"]:
        root = output / source
        _check_data(cfg, root / "data")
        original = load_config(root / "data/config.yaml")
        if (
            original["runtime"]["exp_name"] != source
            or data_settings(original) != data_settings(cfg)
            or _encoder_options(original) != _encoder_options(cfg)
        ):
            raise ValueError(f"Incompatible encoding or preprocessing in {source}")
        records = json.loads((root / "summary/training.json").read_text())
        by_job = {job_id(row["job"]): row for row in records}
        if len(records) != len(jobs) or jobs.keys() != by_job.keys():
            raise ValueError(f"Missing or duplicate jobs in {source}")
        index["encoders"][source] = {}
        for name, job in jobs.items():
            run = root / "runs" / name
            done = json.loads((run / "done.json").read_text())
            if (
                done != by_job[name]
                or tuple(done["job"]) != job
                or done["data_id"] != manifest["data_id"]
            ):
                raise ValueError(f"Incorrect training record at {run}")
            if source == "exp_002":
                # Original EXP_002 included controls. Its pinned refinement kept only knockdowns.
                _checked(run / "done.json", audit["runs"][name]["source"])
            else:
                _checked(run / "draws.npz", index["draws"][name])
            dest = folder / "encoders" / source / f"{name}.pt"
            index["encoders"][source][name] = _extract(cfg, run, done, dest)
        print(f"Verified {len(jobs)} frozen encoders from {source}", flush=True)
    atomic_json_save({**index, "digest": digest(index)}, folder / "probe_inputs.json")


def _index(cfg, folder):
    index = json.loads((folder / "probe_inputs.json").read_text())
    marker = index.pop("digest")
    if digest(index) != marker or index["protocol"] != _protocol(cfg):
        raise ValueError("Changed probe input archive or settings")
    return index


def prepare_inputs(cfg):
    """Publish a single self-contained input archive, even for concurrent launches."""
    dest = _directory(cfg)
    with exclusive(dest.parent / ".inputs.lock"):
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                staged = Path(tmp) / "data"
                _stage(cfg, staged)
                staged.rename(dest)
    _index(cfg, dest)
    return _check_data(cfg, dest)


def load_encoder(cfg, case, seed, source) -> PopulationEncoder:
    folder = _directory(cfg)
    name = job_id((case, seed, "pop"))
    entry = _index(cfg, folder)["encoders"][source][name]
    path = _checked(
        folder / "encoders" / source / f"{name}.pt", entry["encoder_sha256"]
    )
    return _encoder(cfg, torch.load(path, weights_only=True, map_location="cpu"))


def test_draws(cfg, case, seed):
    folder = _directory(cfg)
    name = job_id((case, seed, "pop"))
    path = _checked(
        folder / "draws" / f"{name}.npz", _index(cfg, folder)["draws"][name]
    )
    with np.load(path) as archive:
        return dict(archive)


# Public helper, also imported into test modules.
test_draws.__test__ = False
