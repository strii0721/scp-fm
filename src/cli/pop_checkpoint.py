"""Train or materialize a matched checkpoint without reading another experiment."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import torch

from src.cli.preprocess import code_id, digest, exclusive, shared_root
from src.cli.train_pop_ae import fit, stop_reason
from src.evaluation.pop_fm_eval import DISTANCES
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


@lru_cache(maxsize=16)
def _recorded_code(revision, files):
    """Rebuild historical fingerprints only for offline audits of saved runs."""
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full git revision")
    repo = Path(__file__).resolve().parents[2]
    return digest(
        {
            name: hashlib.sha256(
                subprocess.check_output(["git", "show", f"{revision}:src/{name}"], cwd=repo)
            ).hexdigest()
            for name in files
        }
    )


def training_key(cfg, job, data_id, *, archived_revision=None):
    # Never use a task name, test rounds or scores as a source of training state.
    files = (
        "cli/pop_checkpoint.py",
        "cli/run_pop_fm_val.py",
        "cli/train_pop_ae.py",
        "data/pop_dataset.py",
        "evaluation/pop_monitor.py",
        "evaluation/pop_latent.py",
        "evaluation/pop_fm_eval.py",
        "nn/pop_autoencoder.py",
        "nn/baselines.py",
        "nn/flow_decoder.py",
        "nn/pop_encoder.py",
    )
    if cfg["model"].get("decoder") == "cvae":
        files += ("nn/pop_cvae.py",)
    if "supervision" in cfg["train"]:
        files += ("data/paired_samples.py", "nn/pop_reduction.py")
    code = (
        code_id(*files) if archived_revision is None else _recorded_code(archived_revision, files)
    )
    return digest([code, data_id, job, cfg["train"], cfg["model"], cfg["cells"]])


def _valid_monitor(values):
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not isinstance(values, dict) or not isinstance(values.get("control"), dict):
        return False
    recall = values.get("recall_at_1")
    return (
        finite(recall)
        and 0 <= recall <= 1
        and all(
            finite(row.get(k)) and row[k] >= 0
            for row in (values, values["control"])
            for k in DISTANCES
        )
    )


def _valid_elbo(row, spec):
    for name in ("train_nll", "train_kl", "validation_nll", "validation_kl", "orthogonal"):
        value = row.get(name)
        if type(value) not in (float, int) or not math.isfinite(value):
            return False
    train = row["train_nll"] + row["train_kl"]
    return (
        min(row["train_kl"], row["validation_kl"], row["orthogonal"]) >= 0
        and row.get("train") == train
        and row.get("train_total") == train + spec["lambda_orth"] * row["orthogonal"]
        and row.get("validation") == row["validation_nll"] + row["validation_kl"]
    )


def verify_fit(path, spec, key, *, filename="fit.json"):
    record = json.loads((path / filename).read_text())
    history = json.loads((path / "history.json").read_text())
    reason = stop_reason(history, spec)
    if (
        record["key"] != key
        or not reason
        or record["epochs_completed"] != len(history)
        or record["stop_reason"] != reason
        or history[-1]["stop_reason"] != reason
        or not _valid_monitor(record.get("best_monitor"))
        or any(
            ("monitor" in row)
            != (row["epoch"] % spec["monitor"]["every"] == 0 or row is history[-1])
            or ("monitor" in row and not _valid_monitor(row["monitor"]))
            or (spec.get("objective") == "elbo" and not _valid_elbo(row, spec))
            for row in history
        )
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
            print(f"Fitting {job}", flush=True)
            best, best_monitor = fit(model, data, cfg, job[1], common, device, key)
            history = json.loads((common / "history.json").read_text())
            # Only a verified record may mark the shared fit as complete.
            pending = common / "fit.pending.json"
            atomic_json_save(
                {
                    "key": key,
                    "best": best,
                    "best_monitor": best_monitor,
                    "epochs_completed": len(history),
                    "stop_reason": history[-1]["stop_reason"],
                    "revision": revision,
                    "weights_sha256": checksum(common / "best.pt"),
                    "history_sha256": checksum(common / "history.json"),
                },
                pending,
            )
            verify_fit(common, cfg["train"], key, filename=pending.name)
            pending.replace(common / "fit.json")
        else:
            print(f"Reusing matching checkpoint for {job}", flush=True)
            verify_fit(common, cfg["train"], key)
        for name in ("best.pt", "history.json", "fit.json"):
            shutil.copyfile(common / name, dest / name)
        record = verify_fit(dest, cfg["train"], key)
        model.load_state_dict(torch.load(dest / "best.pt", map_location=device, weights_only=True))
        (common / "resume.pt").unlink(missing_ok=True)
    model.requires_grad_(False).eval()
    return record
