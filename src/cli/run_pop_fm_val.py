"""Run registered stage-one experiments, one model per selected GPU at a time."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from src.utils.config import load_config, save_effective_config


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", help="comma-separated physical GPU indices")
    p.add_argument(
        "--case",
        choices=["state", "correlation", "shape", "variance", "A", "B1", "B2", "B3", "B4", "B5"],
    )
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument("--seed", type=int)
    p.add_argument("--method", choices=["pop", "nonlinear", "raw"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume matching configurations only")
    p.add_argument(
        "--prepare", action="store_true", help="build real data cache and train-only statistics"
    )
    p.add_argument("--report", action="store_true", help="summarize a complete set of runs")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--cache", type=Path, help="node-local cache for EXP_002")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.case and args.fold:
        p.error("Choose --case or --fold")
    if args.fold:
        args.case = f"B{args.fold}"
    return args


def config(args):
    cfg = load_config(args.config)
    cfg["smoke"] = args.smoke
    if args.cache:
        cfg["preprocess"]["output_root"] = str(args.cache)
    cfg["runtime"]["resume"] = args.resume
    if "source" in cfg or cfg["runtime"]["exp_name"] in {"exp_003", "exp_004"}:
        from src.cli.eval_frozen_pop import validate_config

        if args.smoke or args.prepare:
            raise ValueError("Frozen evaluations have no preprocessing, training or smoke mode")
        validate_config(cfg)
        return cfg
    smoke = cfg.pop("smoke_overrides")
    if args.smoke:
        cfg["train"].update(smoke["train"])
        cfg["evaluation"].update(smoke["evaluation"])
        cfg["seeds"] = cfg["seeds"][:1]
    return cfg


def tasks(cfg, args):
    jobs = [
        job
        for job in itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"])
        if all(
            value is None or key == value
            for key, value in zip(job, [args.case, args.seed, args.method])
        )
    ]
    if not jobs:
        raise ValueError("No jobs match requested filters")
    return jobs


def paths(cfg):
    r = cfg["runtime"]
    tag = "smoke" if cfg["smoke"] else "runs"
    return tuple(Path(r[k]) / r["exp_name"] / tag for k in ("output_root", "log_root"))


def job_id(job):
    case, seed, method = job
    return f"{case}_{method}_{seed}"


def identity(cfg, job):
    stable = {k: v for k, v in cfg.items() if k not in ("runtime", "gpus")}
    if "preprocess" in stable:
        stable["preprocess"] = {k: v for k, v in stable["preprocess"].items() if k != "output_root"}
    return hashlib.sha256(json.dumps((stable, job), sort_keys=True).encode()).hexdigest()


def train_one(cfg, job, dest, revision, fingerprint, gpu):
    import torch

    from src.cli.train_pop_ae import fit
    from src.nn.pop_autoencoder import PopAutoencoder
    from src.utils.io import atomic_json_save

    case, seed, method = job
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed + 1000000 * int(cfg["smoke"]))
    if cfg["runtime"]["exp_name"] == "exp_001":
        from src.data.simulation import Simulation
        from src.evaluation.simulation import evaluate

        data = Simulation(cfg, case)
    else:
        from src.data.pop_dataset import RealData
        from src.evaluation.pop_fm_eval import evaluate

        data = RealData(cfg, case)
    model = PopAutoencoder(data.gene_dim, cfg["model"], method).to(device)
    record = {
        "job": job,
        "gpu": gpu,
        "host": socket.gethostname(),
        "gpu_name": gpu_name,
        "revision": revision,
        "fingerprint": fingerprint,
        "started": time.time(),
        "torch": str(torch.__version__),
        "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()),
        "decoder_parameters": sum(p.numel() for p in model.decoder.parameters()),
        "data_id": getattr(data, "data_id", "simulation"),
    }
    print(record, flush=True)
    save_effective_config(cfg, dest / "config.yaml")
    atomic_json_save(record, dest / "started.json")
    best = fit(model, data, cfg, seed, dest, device, fingerprint)
    metric = evaluate(model, data, cfg, seed, dest, device)
    record.update(
        best=best,
        metric=metric,
        ended=time.time(),
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20,
    )
    atomic_json_save(record, dest / "done.json")
    (dest / "resume.pt").unlink(missing_ok=True)
    print(f"Finished {job}: {metric}", flush=True)


def work(cfg, jobs):
    output, logs = paths(cfg)
    if "source" in cfg:
        from src.cli.eval_frozen_pop import evaluate_one as execute
    else:
        execute = train_one
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for job in jobs:
        name = job_id(job)
        dest = output / name
        dest.mkdir(parents=True, exist_ok=True)
        logs.mkdir(parents=True, exist_ok=True)
        # Mutual exclusion over the shared NFS checkout, including cross-node runs.
        with (dest / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            fp = identity(cfg, job)
            done = dest / "done.json"
            previous = dest / "started.json"
            if done.exists():
                if json.loads(done.read_text())["fingerprint"] != fp:
                    raise ValueError(f"Conflicting completed job {name}")
                continue
            if previous.exists() and (
                not cfg["runtime"]["resume"]
                or json.loads(previous.read_text())["fingerprint"] != fp
            ):
                raise ValueError(f"Unfinished job {name}, use --resume with matching settings")
            print(f"{gpu} starting {name}", flush=True)
            with (
                (logs / f"{name}.log").open("a", buffering=1) as stream,
                contextlib.redirect_stdout(stream),
                contextlib.redirect_stderr(stream),
            ):
                try:
                    execute(cfg, job, dest, revision, fp, gpu)
                except BaseException:
                    traceback.print_exc()
                    raise
            print(f"{gpu} completed {name}", flush=True)


def main():
    args = parse_args()
    cfg = config(args)
    if args.prepare:
        from src.cli.preprocess import prepare

        return prepare(cfg)
    if args.report:
        if "source" in cfg:
            from src.cli.eval_frozen_pop import report

            return report(cfg, paths(cfg)[0])
        from src.cli.eval_pop_fm import summarize

        return summarize(cfg, paths(cfg)[0])
    jobs = tasks(cfg, args)
    if args.list:
        print("\n".join(map(job_id, jobs)))
        return
    if args.worker:
        return work(cfg, jobs)
    gpus = (args.gpus or "").split(",")
    if not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("Specify distinct GPU indices via --gpus 0,1")
    procs = []
    for gpu in gpus[: len(jobs)]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "src.cli.run_pop_fm_val", *sys.argv[1:], "--worker"], env=env
            )
        )
    statuses = [p.wait() for p in procs]
    if any(statuses):
        raise SystemExit("A worker failed. Check per-model logs and use --resume after correction.")


if __name__ == "__main__":
    main()
