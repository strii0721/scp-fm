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

from src.cli.preprocess import code_id, digest, prepare, read_manifest
from src.utils.config import load_config, save_effective_config


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", help="comma-separated physical GPU indices")
    p.add_argument(
        "--case",
        choices=["B1", "B2", "B3", "B4", "B5"],
    )
    p.add_argument("--fold", type=int, choices=range(1, 6))
    p.add_argument("--seed", type=int)
    p.add_argument("--method", choices=["pop", "raw", "nonlinear"])
    p.add_argument(
        "--resume", action="store_true", help="resume matching configurations only"
    )
    p.add_argument(
        "--prepare",
        action="store_true",
        help="build real data cache and train-only statistics",
    )
    p.add_argument(
        "--report", action="store_true", help="summarize a complete set of runs"
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--cache", type=Path, help="node-local cache for the Pop-FM expression matrices"
    )
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.case and args.fold:
        p.error("Choose --case or --fold")
    if args.fold:
        args.case = f"B{args.fold}"
    return args


def config(args):
    cfg = load_config(args.config)
    if args.cache:
        cfg["preprocess"]["output_root"] = str(args.cache)
    cfg["runtime"]["resume"] = args.resume
    ev = cfg["evaluation"]
    spec = {
        "exp_001": ("latent", ["pop"]),
        "exp_002": ("reconstruction", ["pop"]),
        "exp_013": ("reconstruction", ["pop"]),
        "exp_016": ("reconstruction", ["pop"]),
        "exp_003": ("comparison", ["pop", "raw"]),
        "exp_004": ("comparison", ["pop", "nonlinear"]),
    }
    pp = cfg["preprocess"]
    if cfg["cases"] != [f"B{i + 1}" for i in range(pp["folds"])] or (
        pp["train_min_cells"] < cfg["cells"]
        or pp["target_min_cells"] < 4 * cfg["cells"]
    ):
        raise ValueError("Invalid held-out target groups or cell thresholds")
    if spec.get(cfg["runtime"]["exp_name"]) != (ev["task"], cfg["methods"]):
        raise ValueError("Unexpected task or method list")
    if min(ev["repeats"], ev["bootstrap"], ev["batch_size"]) < 1:
        raise ValueError("Positive evaluation sizes required")
    if ev["task"] == "latent":
        sizes = ev["sizes"]
        if (
            not sizes
            or sizes != sorted(set(sizes))
            or sizes[0] < 1
            or sizes[-1] != cfg["cells"]
        ):
            raise ValueError(
                "Sample sizes must increase up to the training population size"
            )
        if ev["permutations"] < 1 or not 0 < ev["alpha"] < 1:
            raise ValueError("Invalid permutation test")
    if ev["task"] == "reconstruction":
        ref = ev["reference"]
        if (
            cfg["cells"] % 2
            or min(ref["repeats"], ref["batch_size"]) < 1
            or not 0 < ref["quantile"] <= 1
        ):
            raise ValueError("Invalid real reference settings")
    if cfg["runtime"]["exp_name"] == "exp_016" and cfg.get("supervision", {}).get("baseline") != "exp_013":
        raise ValueError("The supervision comparison requires its original reference")
    if cfg["runtime"]["exp_name"] in ("exp_013", "exp_016"):
        monitor = cfg["train"]["monitor"]
        streams = (
            monitor["seed"],
            monitor["generation_seed"],
            ev["seed"],
            ev["generation_seed"],
        )
        if (
            cfg["model"].get("decoder") != "cvae"
            or cfg["train"].get("objective") != "elbo"
            or not ev.get("paired")
            or any(
                s["ode_steps"] is not None or s["ode_method"] is not None
                for s in (ev, monitor)
            )
            or any(type(v) is not int or v < 0 for v in streams)
            or len(set(streams)) != len(streams)
        ):
            raise ValueError(
                "Expected paired CVAE reconstruction with independent generation streams"
            )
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
    return tuple(
        Path(r[k]) / r["exp_name"] / "runs" for k in ("output_root", "log_root")
    )


def job_id(job):
    case, seed, method = job
    return f"{case}_{method}_{seed}"


def identity(cfg, job):
    stable = {k: v for k, v in cfg.items() if k not in ("runtime", "gpus")}
    if "preprocess" in stable:
        stable["preprocess"] = {
            k: v for k, v in stable["preprocess"].items() if k != "output_root"
        }
    scorer = "pop_latent" if cfg["evaluation"]["task"] == "latent" else "pop_fm_eval"
    files = [f"evaluation/{scorer}.py", "data/pop_dataset.py"]
    if cfg["evaluation"]["task"] == "reconstruction":
        files.extend(
            [
                "evaluation/pop_reference.py",
                "evaluation/pop_w2.py",
                "evaluation/pop_mmd.py",
                "evaluation/reconstruction_report.py",
            ]
        )
    if "paired" in cfg["evaluation"]:
        files.append("evaluation/paired_reconstruction.py")
    evaluation_code = code_id("evaluation/__init__.py", *files)
    return digest((stable, job, evaluation_code))


def artifacts(cfg):
    names = ["draws.npz", "scores.json"]
    if cfg["evaluation"]["task"] == "reconstruction":
        names.extend(["references.npz", "validation_check.json"])
        selected = cfg["evaluation"].get("metrics")
        if selected is None or "mmd2" in selected:
            names.append("mmd_bandwidths.json")
    return names


def train_one(cfg, job, dest, revision, fingerprint, gpu, *, device="cuda:0"):
    import torch

    from src.cli.pop_checkpoint import checkpoint
    from src.data.pop_dataset import RealData
    from src.evaluation import pop_evaluator
    from src.nn.pop_autoencoder import PopAutoencoder
    from src.preprocess.pop_fm_preprocess import checksum
    from src.utils.io import atomic_json_save

    case, seed, method = job
    device = torch.device(device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data = RealData(cfg, case)
    torch.manual_seed(seed)
    model = PopAutoencoder(data.gene_dim, cfg["model"], method)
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
        "data_id": data.data_id,
    }
    if "supervision" in cfg["train"]:
        initial = hashlib.sha256()
        for value in model.state_dict().values():
            initial.update(value.detach().contiguous().numpy())
        record["initial_sha256"] = initial.hexdigest()
    model.to(device)
    print(record, flush=True)
    save_effective_config(cfg, dest / "config.yaml")
    atomic_json_save(record, dest / "started.json")
    source = checkpoint(model, data, cfg, job, dest, device, revision)
    pop_evaluator(cfg).evaluate(model, data, seed, dest, device)
    record.update(
        fit=source,
        files={name: checksum(dest / name) for name in artifacts(cfg)},
        ended=time.time(),
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if gpu_name else None,
    )
    atomic_json_save(record, dest / "done.json")
    print(f"Finished {job}", flush=True)


def work(cfg, jobs):
    from src.cli.eval_pop_fm import verify_job

    output, logs = paths(cfg)
    data_id = read_manifest(output.parent / "data")["data_id"]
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
                verify_job(cfg, dest, job, data_id)
                continue
            if previous.exists() and (
                not cfg["runtime"]["resume"]
                or json.loads(previous.read_text())["fingerprint"] != fp
            ):
                raise ValueError(
                    f"Unfinished job {name}, use --resume with matching settings"
                )
            print(f"{gpu} starting {name}", flush=True)
            with (
                (logs / f"{name}.log").open("a", buffering=1) as stream,
                contextlib.redirect_stdout(stream),
                contextlib.redirect_stderr(stream),
            ):
                try:
                    train_one(cfg, job, dest, revision, fp, gpu)
                except BaseException:
                    traceback.print_exc()
                    raise
            print(f"{gpu} completed {name}", flush=True)


def prepare_experiment(cfg):
    manifest = prepare(cfg)
    if "paired" in cfg["evaluation"]:
        from src.evaluation.paired_reconstruction import reference_archive

        reference_archive(cfg, manifest["data_id"])
    return manifest


def main():
    os.umask(0o077)
    args = parse_args()
    cfg = config(args)
    paired = "supervision" in cfg
    if paired:
        from src.cli.supervision import prepare_arms, report, work_pairs

        if args.prepare:
            return prepare_arms(cfg)
        if args.report:
            return report(cfg)
    if args.prepare:
        return prepare_experiment(cfg)
    if args.report:
        from src.cli.eval_pop_fm import summarize

        return summarize(cfg, paths(cfg)[0])
    jobs = tasks(cfg, args)
    if args.list:
        if paired:
            from src.cli.supervision import arm_configs

            print("\n".join(f"{arm}/{job_id(job)}" for job in jobs for arm in arm_configs(cfg)))
        else:
            print("\n".join(map(job_id, jobs)))
        return
    if args.worker:
        return work_pairs(cfg, jobs) if paired else work(cfg, jobs)
    gpus = (args.gpus or "").split(",")
    if not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("Specify distinct GPU indices via --gpus 0,1")
    if paired:
        prepare_arms(cfg)
    else:
        prepare_experiment(cfg)
    procs = []
    for gpu in gpus[: len(jobs)]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "src.cli.run_pop_fm_val",
                    *sys.argv[1:],
                    "--worker",
                ],
                env=env,
            )
        )
    statuses = [p.wait() for p in procs]
    if any(statuses):
        raise SystemExit(
            "A worker failed. Check per-model logs and use --resume after correction."
        )


if __name__ == "__main__":
    main()
