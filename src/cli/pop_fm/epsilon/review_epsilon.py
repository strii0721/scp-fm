"""Fit epsilon once per split and call the original versioned benchmark in isolation."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from src import SOURCE_ROOT
from src.review.epsilon.shared import guard, read, save
from src.utils.config import load_config


def archived(env):
    """Isolate the archived src package from the model and never edit old runs."""
    rev = env["revision"]
    if re.fullmatch("[0-9a-f]{40}", rev) is None:
        raise ValueError("A pinned benchmark commit is required")
    with tempfile.TemporaryDirectory(prefix="pop-eval-") as d:
        base = Path(d)
        with (base / "protocol.tar").open("wb") as f:
            subprocess.run(
                ["git", "archive", rev, "src", "configs", "resources"],
                stdout=f,
                check=True,
            )
        subprocess.run(["tar", "-xf", "protocol.tar"], cwd=base, check=True)
        (base / "data").symlink_to(env["data"], target_is_directory=True)
        save(base / "job.json", env)
        bridge = SOURCE_ROOT / "review" / "epsilon" / "benchmark.py"
        subprocess.run(
            [sys.executable, "-B", str(bridge), "job.json"], cwd=base, check=True
        )


def subset(values, choice, label):
    if choice is None:
        return values
    if len(set(choice)) != len(choice) or not set(choice) <= set(values):
        raise ValueError(f"Unregistered {label}")
    return choice


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        choices=["all", "prepare", "projection", "fit", "score", "summary"],
        default="all",
    )
    parser.add_argument("--gpus", default="0", help="One GPU index per worker or cpu")
    parser.add_argument("--split", type=int, nargs="+")
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--round", type=int, nargs="+")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--original-outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not args.gpus.isdecimal() and args.gpus != "cpu":
        parser.error("Expected one GPU index or cpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.gpus == "cpu" else args.gpus
    cfg = load_config(args.config)
    name = cfg["runtime"]["exp_name"]
    dest = (Path(cfg["runtime"]["output_root"]) / name).resolve()
    scratch = (args.scratch or Path(cfg["runtime"]["scratch"])) / name
    env = {
        **cfg["review"],
        "encoding": cfg["encoding"],
        "name": name,
        "archive_root": str(args.original_outputs.resolve()),
        "dest": str(dest),
        "scratch": str(scratch.resolve()),
        "data": str(args.data.resolve()),
        "device": "cuda:0" if args.gpus != "cpu" else "cpu",
        "code": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    if name == f"exp_{env['source']:03}" or not re.fullmatch(r"exp_[0-9]{3}", name):
        raise ValueError("Expected an isolated experiment result folder")
    env.update(
        selected=subset(env["splits"], args.split, "split"),
        runs=subset(env["seeds"], args.seed, "seed"),
        round_ids=subset(list(range(env["rounds"])), args.round, "round"),
    )
    with guard(dest / ".config.lock"):
        if (dest / "config.json").exists() and read(dest / "config.json") != cfg:
            raise ValueError("Registered settings changed")
        save(dest / "config.json", cfg)
    full = not (args.split or args.seed or args.round)
    stages = (
        ["prepare", "fit", "score"] + (["summary"] if full else [])
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        env["stage"] = stage
        print(name, stage, env["code"], env["selected"], env["runs"], flush=True)
        if stage == "fit":
            from src.review.epsilon.fit import run

            run(env)
        else:
            archived(env)


if __name__ == "__main__":
    main()
