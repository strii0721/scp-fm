"""Run independent SC-FM studies on the same registered Norman splits."""

import argparse
import os
import socket
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.data.scp_fm.epsilon_cellflow import prepare, verified_split
from src.review.epsilon.shared import guard, read, save, sha, tag
from src.utils.config import load_config


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def test_data(cfg, project, split):
    data, _, genes, symbols, _ = verified_split(cfg, project, split)
    names = sorted(data.test)
    return data, names, genes, symbols


def test_means(data, names):
    return np.stack([data.x[data.test[key]].mean(0, dtype="f8") for key in names])


def archived_spec(root, cfg):
    """Allow only the recorded directory and number changes for the two original runs."""
    path = root / "provenance" / "config.json"
    if not path.exists():
        return None
    record = read(path)
    old = record["config"]
    runtime = old["runtime"]
    name = {"exp_001": "exp_080", "exp_002": "exp_081"}.get(runtime["exp_name"])
    if not name or (runtime["output_root"], runtime["log_root"]) != (
        "outputs/sc_fm",
        "logs/sc_fm",
    ):
        raise ValueError("Unknown SC-FM archive layout")
    new_runtime = {
        **runtime,
        "exp_name": name,
        "output_root": "outputs",
        "log_root": "logs",
    }
    if (
        root.name != name
        or {**old, "runtime": new_runtime} != cfg
        or read(root / "config.json") != {**record, "config": cfg}
    ):
        raise ValueError("Archive does not match the registered study")
    return record


def job_stamp(cfg, split, seed, *, commit=None):
    return tag([cfg, split, seed, commit or revision()])


def job_dir(root, split, seed):
    return root / f"split_{split}" / f"seed_{seed}"


def checked_job(root, cfg, split, seed):
    dest = job_dir(root, split, seed)
    done = read(dest / "done.json")
    record = archived_spec(root, cfg) or {"config": cfg, "revision": revision()}
    expected = job_stamp(record["config"], split, seed, commit=record["revision"])
    if (
        done["run_id"] != expected
        or done["revision"] != record["revision"]
        or (done["split"], done["seed"]) != (split, seed)
        or any(sha(dest / k) != val for k, val in done["files"].items())
    ):
        raise ValueError(f"Changed experiment or files in {dest}")
    return done


def dispatch(name, run_job, summarize):
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("prepare", "run", "summary"))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--jobs", default="all", help="Comma-separated split:seed pairs"
    )
    args = parser.parse_args()
    cfg = load_config(f"configs/experiments/{name}.yaml")
    if cfg["runtime"]["exp_name"] != name:
        raise ValueError("Wrong experiment configuration")
    project = args.project.resolve()
    out = project / cfg["runtime"]["output_root"] / name
    out.mkdir(exist_ok=True, parents=True)
    original = archived_spec(out, cfg)
    spec = {"config": cfg, "revision": original["revision"] if original else revision()}
    metadata = out / "config.json"
    if args.stage == "prepare":
        with guard(out / ".prepare"):
            if metadata.is_file() and read(metadata) != spec:
                raise ValueError("Output belongs to another experiment revision")
            plan = prepare(cfg, project)
            if original:
                if tag(plan) != tag(
                    {int(k): v for k, v in read(out / "plan.json").items()}
                ):
                    raise ValueError("Archived split changed")
                return
            save(out / "plan.json", plan)
            save(metadata, spec)
        return
    if read(metadata) != spec:
        raise ValueError("Configuration or branch differs from preparation")
    splits = cfg["cellflow"]["splits"]
    jobs = [(split, seed) for seed in cfg["seeds"] for split in splits]
    if args.stage == "summary":
        for pair in jobs:
            checked_job(out, cfg, *pair)
        with guard(out / ".summary"):
            summarize(cfg, project, out)
        return
    if args.jobs != "all":
        pairs = [tuple(map(int, z.split(":"))) for z in args.jobs.split(",")]
        if len(set(pairs)) != len(pairs) or not set(pairs) <= set(jobs):
            raise ValueError("Unregistered or duplicate job")
        jobs = pairs
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker index")
    if original:
        # Do not mix newly trained jobs with an immutable experiment revision.
        for split, seed in jobs[args.worker :: args.workers]:
            checked_job(out, cfg, split, seed)
            print("Verified archived fit", split, seed)
        return
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    for split, seed in jobs[args.worker :: args.workers]:
        dest = job_dir(out, split, seed)
        with guard(dest / ".job"):
            if (dest / "done.json").exists():
                checked_job(out, cfg, split, seed)
                print("Verified existing fit", split, seed)
                continue
            meta = {
                "run_id": job_stamp(cfg, split, seed),
                "split": split,
                "seed": seed,
                "revision": revision(),
                "host": socket.gethostname(),
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device": torch.cuda.get_device_name(0),
            }
            print("Starting", meta, flush=True)
            files, details = run_job(cfg, project, split, seed, dest, device)
            save(
                dest / "done.json",
                dict(**meta, files={f: sha(dest / f) for f in files}, details=details),
            )
            print("Completed", split, seed, details, flush=True)
