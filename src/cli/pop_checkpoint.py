"""Train or materialize a matched checkpoint without reading another experiment."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from src.cli.preprocess import code_id, digest, exclusive, shared_root
from src.cli.train_pop_ae import fit
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def training_key(cfg, job, data_id):
    # Never use a task name, test rounds or scores as a source of training state.
    code = code_id(
        "cli/pop_checkpoint.py",
        "cli/run_pop_fm_val.py",
        "cli/train_pop_ae.py",
        "data/pop_dataset.py",
        "nn/pop_autoencoder.py",
        "nn/baselines.py",
        "nn/flow_decoder.py",
        "nn/pop_encoder.py",
    )
    return digest([code, data_id, job, cfg["train"], cfg["model"], cfg["cells"]])


def verify_fit(path, spec, key):
    record = json.loads((path / "fit.json").read_text())
    history = json.loads((path / "history.json").read_text())
    if (
        record["key"] != key
        or len(history) != spec["epochs"]
        or min(history, key=lambda r: r["validation"]) != record["best"]
        or checksum(path / "history.json") != record["history_sha256"]
        or checksum(path / "best.pt") != record["weights_sha256"]
    ):
        raise ValueError(f"Invalid training history or checkpoint at {path}")
    return record


def checkpoint(model, data, cfg, job, dest: Path, device, revision):
    key = training_key(cfg, job, data.data_id)
    common = shared_root(cfg) / "models" / key
    with exclusive(common / ".lock"):
        if not (common / "fit.json").exists():
            print(f"Training {job} from initialization", flush=True)
            best = fit(model, data, cfg, job[1], common, device, key)
            atomic_json_save(
                {
                    "key": key,
                    "best": best,
                    "revision": revision,
                    "weights_sha256": checksum(common / "best.pt"),
                    "history_sha256": checksum(common / "history.json"),
                },
                common / "fit.json",
            )
            (common / "resume.pt").unlink(missing_ok=True)
        else:
            print(f"Reusing matching checkpoint for {job}", flush=True)
        verify_fit(common, cfg["train"], key)
        for name in ("best.pt", "history.json", "fit.json"):
            shutil.copyfile(common / name, dest / name)
    record = verify_fit(dest, cfg["train"], key)
    model.load_state_dict(torch.load(dest / "best.pt", map_location=device, weights_only=True))
    model.requires_grad_(False).eval()
    return record
