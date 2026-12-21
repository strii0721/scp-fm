"""Read-only evaluation of the exact EXP_002 checkpoints, with separate EXP_003/004 outputs."""

from __future__ import annotations

import itertools
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from src.cli.run_pop_fm_val import identity, job_id
from src.data.pop_dataset import RealData
from src.evaluation import pop_fm_eval, pop_latent
from src.nn.pop_autoencoder import PopAutoencoder
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def validate_config(cfg):
    name, ev = cfg["runtime"]["exp_name"], cfg["evaluation"]
    if name not in {"exp_003", "exp_004"} or cfg.get("source", {}).get("experiment") != "exp_002":
        raise ValueError("Expected a frozen evaluation with EXP_002 as its source")
    if cfg["smoke"] or min(ev["batch_size"], ev["repeats"], ev["bootstrap"]) < 1:
        raise ValueError("Only formal evaluations with positive sample counts are supported")
    if name == "exp_003":
        sizes = ev["sizes"]
        if not sizes or sizes != sorted(set(sizes)) or sizes[0] < 1 or sizes[-1] != cfg["cells"]:
            raise ValueError("Sample sizes must increase up to the source population size")
    else:
        paired_settings(cfg)


def paired_settings(cfg):
    paired = load_config(cfg["paired_config"])
    paired["smoke"] = False
    if paired["runtime"]["exp_name"] != "exp_003":
        raise ValueError("Expected EXP_003 draws")
    validate_config(paired)
    for key in ("source", "cases", "methods", "seeds", "cells"):
        if paired[key] != cfg[key]:
            raise ValueError(f"Inconsistent paired evaluation: {key}")
    if cfg["evaluation"]["repeats"] > paired["evaluation"]["repeats"]:
        raise ValueError("EXP_004 cannot use more rounds than EXP_003")
    return paired


def source_root(cfg):
    return Path(cfg["runtime"]["output_root"]) / cfg["source"]["experiment"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_run(cfg, job):
    """Match the selected run, not the most recent checkpoint in a directory."""
    path = source_root(cfg) / "runs" / job_id(job)
    saved = load_config(path / "config.yaml")
    done = read_json(path / "done.json")
    if (
        saved["smoke"]
        or saved["runtime"]["exp_name"] != cfg["source"]["experiment"]
        or tuple(done["job"]) != job
        or done["fingerprint"] != identity(saved, job)
        or done["data_id"] != cfg["source"]["data_id"]
        or saved["cells"] != cfg["cells"]
    ):
        raise ValueError(f"Wrong source run for {job_id(job)}")
    history = read_json(path / "history.json")
    if (
        len(history) != saved["train"]["epochs"]
        or min(history, key=lambda x: x["validation"]) != done["best"]
    ):
        raise ValueError(f"Unverified model selection for {job_id(job)}")
    weights = path / "best.pt"
    return (
        saved,
        weights,
        {
            "data_id": done["data_id"],
            "source_job": job_id(job),
            "source_revision": done["revision"],
            "source_fingerprint": done["fingerprint"],
            "best_epoch": done["best"]["epoch"],
            "weights_sha256": checksum(weights),
        },
    )


def completed(cfg, job, dest, source):
    record = read_json(dest / "done.json")
    if (
        tuple(record["job"]) != job
        or record["fingerprint"] != identity(cfg, job)
        or any(record[k] != v for k, v in source.items())
    ):
        raise ValueError(f"Incorrect task or source checkpoint: {dest}")
    for name in ("draws.npz", "scores.json"):
        if checksum(dest / name) != record["files"][name]:
            raise ValueError(f"Changed {name} in {dest}")
    return record


def paired_draws(cfg, job, source, data):
    """Verify all IDs, pool membership, label ordering and permutation streams before decoding."""
    paired = paired_settings(cfg)
    dest = Path(cfg["runtime"]["output_root"]) / "exp_003" / "runs" / job_id(job)
    record = completed(paired, job, dest, source)
    result = {}
    with np.load(dest / "draws.npz") as archive:
        for _, _, key, ids, seeds in pop_latent.sampling_plan(data, paired):
            saved = archive[key]
            if not np.array_equal(saved, ids) or not np.array_equal(
                archive[key + "_shuffle"], seeds
            ):
                raise ValueError(f"Draws do not match EXP_003: {key}")
            result[key] = saved
        if len(archive.files) != 2 * len(result):
            raise ValueError("Unexpected EXP_003 draws")
    return result, record["files"]["draws.npz"]


def evaluate_one(cfg, job, dest, revision, fingerprint, gpu):
    case, seed, method = job
    device = torch.device("cuda:0")
    saved, weights, source = source_run(cfg, job)
    record = dict(
        job=job,
        gpu=gpu,
        host=socket.gethostname(),
        revision=revision,
        fingerprint=fingerprint,
        started=time.time(),
        torch=str(torch.__version__),
        gpu_name=torch.cuda.get_device_name(device),
        **source,
    )
    print(record, flush=True)
    save_effective_config(cfg, dest / "config.yaml")
    atomic_json_save(record, dest / "started.json")
    # Runtime cache paths may differ between nodes, but data and row checksums may not.
    saved["runtime"]["output_root"] = cfg["runtime"]["output_root"]
    saved["preprocess"]["output_root"] = cfg["preprocess"]["output_root"]
    data = RealData(saved, case)
    if data.data_id != source["data_id"]:
        raise ValueError("Source data version changed")
    model = PopAutoencoder(data.gene_dim, saved["model"], method)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False).eval()
    torch.cuda.reset_peak_memory_stats(device)
    if cfg["runtime"]["exp_name"] == "exp_003":
        pop_latent.evaluate(model.encoder.to(device), data, cfg, method, dest, device)
    else:
        draws, record["exp_003_draws_sha256"] = paired_draws(cfg, job, source, data)
        pop_fm_eval.evaluate(model.to(device), data, cfg, seed, dest, device, paired_draws=draws)
    record["files"] = {name: checksum(dest / name) for name in ("scores.json", "draws.npz")}
    record.update(ended=time.time(), peak_mib=torch.cuda.max_memory_allocated(device) / 2**20)
    atomic_json_save(record, dest / "done.json")


def report(cfg, root):
    from src.evaluation.latent_report import latent_report

    manifest = read_json(source_root(cfg) / "data/manifest.json")
    if manifest["data_id"] != cfg["source"]["data_id"]:
        raise ValueError("Incorrect source manifest")
    latent = cfg["runtime"]["exp_name"] == "exp_003"
    records, draws_by_case = [], {}
    for job in itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]):
        _, _, source = source_run(cfg, job)
        path = root / job_id(job)
        record = completed(cfg, job, path, source)
        if latent:
            digest = record["files"]["draws.npz"]
            if draws_by_case.setdefault(job[0], digest) != digest:
                raise ValueError(f"Different draws for {job_id(job)}")
        else:
            paired = root.parent.parent / "exp_003" / "runs" / job_id(job)
            prior = completed(paired_settings(cfg), job, paired, source)
            if record["exp_003_draws_sha256"] != prior["files"]["draws.npz"]:
                raise ValueError("EXP_003 draws have changed")
            with np.load(path / "draws.npz") as current, np.load(paired / "draws.npz") as prev:
                if len(current.files) * 2 != len(prev.files):
                    raise ValueError("Incomplete reconstruction draws")
                for key in current.files:
                    if not np.array_equal(
                        current[key][:2], prev[key][:, : cfg["evaluation"]["repeats"]]
                    ):
                        raise ValueError("Reconstruction used different samples")
        records.append(record)
    dest = root.parent / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    if latent:
        latent_report(cfg, root, dest, manifest)
    else:
        pop_fm_eval.real_report(cfg, root, dest, manifest=manifest)
    atomic_json_save(records, dest / "sources.json")
    print(f"Verified and summarized {len(records)} evaluations in {dest}")
