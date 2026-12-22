"""EXP_011. Score existing frozen models. No training code is called."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.evaluation.replay_inputs import check_sources, output, signature, source, unit
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def report(cfg, jobs, dest, check_files):
    from src.cli.eval_pop_fm import write_csv
    from src.evaluation.replay_report import summarize

    root = output(cfg) / "runs"
    results = summarize(cfg, jobs, root, dest)
    errors = []
    gap = np.zeros(len(cfg["sources"]))
    refgap = 0.0
    artifacts = []
    for job in jobs:
        folder = unit(root, job)
        with np.load(folder / "replay.npz") as data:
            gap = np.maximum(gap, data["draw_gap"].max(axis=(1, 2)))
            refgap = max(refgap, float(data["reference_gap"]))
            for m, sha in zip(cfg["sources"], data["generated_sha256"], strict=True):
                f = folder / (m + ".npy.gz")
                if check_files and checksum(f) != sha:
                    raise ValueError(f"Changed reconstruction {f}")
                artifacts.append(
                    dict(
                        **job,
                        source=m,
                        file=str(f.relative_to(output(cfg))),
                        sha256=sha,
                    )
                )
    for row in results:
        if row["scheme"] != "A":
            continue
        name = row["source"]
        orig = json.loads((source(cfg, name) / "summary/summary.json").read_text())[
            "sw2"
        ]
        fields = ("input", "holdout", "t_model", "tau")
        diffs = {f: abs(orig[f] - row[f]) for f in fields}
        error = gap[cfg["sources"].index(name)]
        errors.append(
            dict(source=name, max_draw_gap=error, max_reference_gap=refgap, **diffs)
        )
        if (
            not np.isfinite(error)
            or max(diffs.values()) > cfg["replay"]["overall_atol"]
            or error > cfg["replay"]["draw_atol"]
            or refgap > cfg["replay"]["reference_atol"]
            or row["supported"] != orig["supported"]
        ):
            raise ValueError(f"A replay drift at {name}: {errors[-1]}")
    write_csv(dest / "audit.csv", errors)
    write_csv(dest / "generated.csv", artifacts)
    print(
        f"Checked {len(artifacts)} generated batches and {len(results)} comparisons",
        flush=True,
    )


def launch(args):
    groups = args.gpus.split(",")
    if len(groups) != len(set(groups)) or not all(g.isdigit() for g in groups):
        raise ValueError("Provide distinct GPU indices")
    children = []
    for number, gpu in enumerate(groups):
        command = [
            sys.executable,
            "-m",
            "src.cli.replay",
            "--config",
            args.config,
            "--worker",
            str(number),
            str(len(groups)),
        ]
        if args.cache:
            command += ["--cache", args.cache]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        children.append(subprocess.Popen(command, env=env))
    statuses = [p.wait() for p in children]
    if any(statuses):
        raise RuntimeError(f"Replay worker status codes: {statuses}")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache")
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--prepare", action="store_true")
    stage.add_argument(
        "--workers", type=int, help="Compute exact empirical reference distances on CPU"
    )
    stage.add_argument(
        "--gpus", help="Regenerate archived outputs and score them, e.g. 1,3,5"
    )
    stage.add_argument("--worker", nargs=2, type=int, help=argparse.SUPPRESS)
    stage.add_argument("--report", action="store_true")
    stage.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["runtime"]["exp_name"] != "exp_011" or cfg["sources"] != [
        "exp_002",
        "exp_006",
        "exp_009",
        "exp_010",
    ]:
        raise ValueError("Invalid EXP_011 replay destinations or sources")
    if args.cache:
        cfg["preprocess"]["output_root"] = args.cache
    root = output(cfg)
    plan = root / "plan.json"
    dest = root / "summary"
    if args.prepare:
        from src.utils.config import save_effective_config
        from src.utils.io import atomic_json_save

        data = check_sources(cfg)
        if plan.exists() and json.loads(plan.read_text()) != data:
            raise ValueError("Source plan changed")
        atomic_json_save(data, plan)
        save_effective_config(cfg, root / "config.yaml")
        return
    data = json.loads(plan.read_text())
    if data["protocol"] != signature(cfg):
        raise ValueError("Protocol changed after preparation")
    jobs = data["jobs"]
    if args.workers is not None:
        from src.evaluation.replay_ot import compute

        if args.workers < 1:
            raise ValueError("Expected positive CPU worker count")
        compute(cfg, jobs, args.workers)
    elif args.gpus:
        launch(args)
    elif args.worker:
        from src.evaluation.replay_scores import evaluate

        i, n = args.worker
        # Whole runs per device. Model state and generation batch sizes are unchanged.
        runs = list(dict.fromkeys((j["case"], j["seed"]) for j in jobs))
        subset = set(runs[i::n])
        evaluate(cfg, [j for j in jobs if (j["case"], j["seed"]) in subset], "cuda:0")
    elif args.report:
        report(cfg, jobs, dest, True)
    elif args.verify:
        if data != check_sources(cfg):
            raise ValueError("Source verification failed")
        with tempfile.TemporaryDirectory() as tmp:
            report(cfg, jobs, Path(tmp), True)
            for path in Path(tmp).glob("*.csv"):
                if path.read_bytes() != (dest / path.name).read_bytes():
                    raise ValueError(f"Different report: {path.name}")
        print("Rebuilt all tables from scored draws and verified saved generations.")
    else:
        raise ValueError("Missing replay stage")


if __name__ == "__main__":
    main()
