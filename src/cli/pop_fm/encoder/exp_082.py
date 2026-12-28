"""Run one stage of Pop-FM EXP_082 without changing the fixed data or the original runs."""

import argparse
import os
import socket
import subprocess
from pathlib import Path

import torch

from src.data.pop_fm.encoder_inputs import load_lines
from src.preprocess.pop_fm.cache import exclusive
from src.review.epsilon.shared import read, save, sha, tag
from src.utils.config import load_config, save_effective_config

TRAIN_SOURCES = (
    "src/cli/pop_fm/encoder/train.py",
    "src/data/pop_fm/encoder_simulation.py",
    "src/data/pop_fm/encoder_inputs.py",
    "src/nn/pop_fm/alpha/encoder_study.py",
    "src/nn/pop_fm/alpha/pop_encoder.py",
    "src/nn/pop_fm/alpha/baselines.py",
    "src/cli/pop_fm/reconstruction/refine_train.py",
)


def training_config(root, cfg):
    """Preserve the input to the original fit signature after renumbering."""
    if cfg["runtime"]["exp_name"] != "exp_082" or root.name != "exp_082":
        raise ValueError("EXP_082 requires its own output directory")
    archive = root / "provenance" / "config.yaml"
    if not archive.exists():
        return cfg
    original = load_config(archive)
    runtime = original["runtime"]
    if (
        runtime["exp_name"] != "exp_079"
        or {**original, "runtime": {**runtime, "exp_name": "exp_082"}} != cfg
        or load_config(root / "config.yaml") != cfg
    ):
        raise ValueError("Archive does not match the registered encoder study")
    return original


def jobs(cfg, chosen, index, count):
    registered = [
        (method, seed)
        for seed in cfg["study"]["seeds"]
        for method in cfg["study"]["models"]
    ]
    pairs = (
        registered
        if chosen == "all"
        else [(x.split(":")[0], int(x.split(":")[1])) for x in chosen.split(",")]
    )
    if (
        not 0 <= index < count
        or len(set(pairs)) != len(pairs)
        or not set(pairs) <= set(registered)
    ):
        raise ValueError("Specify unique registered model:seed pairs")
    return pairs[index::count]


def prepare(cfg, root, signature, revision):
    lines = load_lines(cfg, audit=True)
    control = cfg["preprocess"]["control_label"]
    counts = {}
    for line in lines:
        counts[line.name] = {}
        for role in ("fit", "validation", "test"):
            pool = getattr(line.part, role)
            sizes = [len(v) for k, v in pool.items() if k != control]
            counts[line.name][role] = {
                "conditions": len(sizes),
                "minimum": min(sizes),
                "maximum": max(sizes),
                "cells": sum(sizes),
                "ntc": len(pool.get(control, [])),
            }
    with exclusive(root / ".prepare"):
        path = root / "manifest.json"
        if path.exists() and read(path)["signature"] != signature:
            raise RuntimeError("Different study already present")
        save_effective_config(cfg, root / "config.yaml")
        save(
            path,
            {
                "signature": signature,
                "data_id": cfg["study"]["data_id"],
                "revision": revision,
                "counts": counts,
            },
        )
        save(root / "checks" / (socket.gethostname() + ".json"), read(path))
    print("Fixed dataset, input files and samples verified", counts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--config", default="configs/experiments/exp_082.yaml")
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "reference", "score", "summary"),
        required=True,
    )
    parser.add_argument("--jobs", default="all")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpu-workers", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    cfg = load_config(args.config)
    rt = cfg["runtime"]
    root = args.project.resolve() / rt["output_root"] / rt["exp_name"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    signature = tag([training_config(root, cfg), {p: sha(p) for p in TRAIN_SOURCES}])
    if args.stage == "prepare":
        prepare(cfg, root, signature, revision)
        return
    if read(root / "manifest.json")["signature"] != signature:
        raise ValueError(
            "Training code or protocol changed. Check the registered snapshot."
        )
    if args.stage == "summary":
        from src.evaluation.pop_fm.encoder.report import summarize

        summarize(cfg, root, signature, revision)
        return
    if (
        read(root / "checks" / (socket.gethostname() + ".json"))["signature"]
        != signature
    ):
        raise ValueError("Run prepare on this node before using its cache")
    if args.stage == "reference":
        from src.evaluation.pop_fm.encoder.reference import reference

        with exclusive(root / ".reference"):
            reference(
                cfg, root, signature, revision, args.cpu_workers or rt["cpu_workers"]
            )
        return
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    lines = load_lines(cfg)
    if args.stage == "train":
        from .train import fit as run
    else:
        from src.evaluation.pop_fm.encoder.score import score as run
    for method, seed in jobs(cfg, args.jobs, args.worker, args.workers):
        dest = root / "runs" / method / f"seed_{seed}"
        with exclusive(dest / ".job"):
            run(lines, cfg, method, seed, dest, signature, revision, device)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
