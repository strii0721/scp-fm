"""A fit and evaluation entry point for independent distribution-code experiments."""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from src.cli.pop_fm.reconstruction.pop_diagnosis import revision
from src.data.benchmarks.poppert_norman import load
from src.evaluation.pop_fm.reconstruction.interval_population import evaluate, report
from src.nn.pop_fm.beta.grouped.fit_interval import arrays, ensure
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read
from src.utils.modules import load_component

REFERENCES = ("resample", "pair")


def dataset(cfg, prepare):
    if cfg.get("data_loader"):
        return load_component(cfg["data_loader"]).open_data(cfg, prepare)
    data = load(cfg["study"], prepare=prepare)
    assert data.plan == read(Path(cfg["study"]["root"]) / "plan.json")
    return data


def folder(cfg):
    return Path("outputs") / cfg["runtime"]["exp_name"]


def location(cfg, arm, seed):
    root = Path(cfg["encoding"]["shared"]) if arm in REFERENCES else folder(cfg)
    return root / arm / f"seed_{seed}"


def evaluation_factory(method):
    factory = load_component(method.get("prepare_module") or method["module"])
    if not callable(getattr(factory, "create", None)):
        raise TypeError(f"No evaluation factory in {factory.__name__}")
    return factory


def entry(cfg, arm, seed, info):
    md = None
    extra = None
    if arm not in REFERENCES:
        builder = load_component(cfg["method"]["module"])
        md = evaluation_factory(cfg["method"])
        extra = [checksum(Path(builder.__file__)), cfg["method"]]
        if md is not builder:
            extra.append(checksum(Path(md.__file__)))
        if hasattr(md, "checkpoint"):
            extra.append(md.checkpoint(cfg, arm, seed))
    key = code_id(
        "evaluation/pop_fm/reconstruction/interval_population.py",
        "evaluation/pop_fm/reconstruction/pop_diagnosis.py",
        "evaluation/pop_fm/reconstruction/decoder_benchmark.py",
    )
    return md, digest([key, cfg["evaluation"], arm, seed, info["hash"], extra])


def process(cfg, arm, seed):
    data = dataset(cfg, False)
    device = torch.device("cuda:0")
    basis, info = arrays(cfg, data)
    md, key = entry(cfg, arm, seed, info)
    path = location(cfg, arm, seed)
    with exclusive(path / "job.lock"):
        if (path / "score.json").exists():
            if read(path / "score.json")["identity"] != key:
                raise RuntimeError("Different completed evaluation")
            return
        model = md.create(cfg, basis, arm, seed, device) if md else None
        if model is not None and hasattr(model, "info"):
            atomic_json_save(model.info, path / "model.json")
        evaluate(cfg, data, basis, model, arm, seed, device, path)
        atomic_json_save(
            {
                "identity": key,
                "revision": revision(),
                "dictionary": info["hash"],
                "arm": arm,
                "seed": seed,
            },
            path / "score.json",
        )


def collect(cfg):
    data = dataset(cfg, False)
    _, info = arrays(cfg, data)
    records = {}
    for arm in [*cfg["method"]["arms"], *REFERENCES]:
        records[arm] = []
        for seed in cfg["seeds"]:
            path = location(cfg, arm, seed)
            if read(path / "score.json")["identity"] != entry(cfg, arm, seed, info)[1]:
                raise ValueError("Unmatched scores")
            records[arm].append(path)
    report(cfg, folder(cfg), records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int)
    p.add_argument("--arm")
    p.add_argument(
        "--stage", choices=("all", "prepare", "evaluate", "report"), default="all"
    )
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.worker:
        process(cfg, args.arm, args.seed)
        return
    if args.stage == "report":
        collect(cfg)
        return
    cards = args.gpus.split(",")
    if not all(card.isdecimal() for card in cards) or len(set(cards)) != len(cards):
        raise ValueError("Invalid GPU list")
    home = folder(cfg)
    with exclusive(home / "prepare.lock"):
        if (home / "config.yaml").exists() and load_config(home / "config.yaml") != cfg:
            raise ValueError("Different configuration")
        save_effective_config(cfg, home / "config.yaml")
    if args.stage == "prepare":
        device = torch.device("cuda:0")
        data = dataset(cfg, True)
        info = ensure(cfg, data, device)
        if cfg["method"].get("prepare_module"):
            fitted, marker = arrays(cfg, data)
            load_component(cfg["method"]["prepare_module"]).prepare(
                cfg, data, fitted, marker, device
            )
        print(info, flush=True)
        return
    if args.stage == "all":
        # Fit in a separate process so no training data or GPU allocations persist.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.cli.pop_fm.distribution.interval_population",
                "--config",
                args.config,
                "--stage",
                "prepare",
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[0]),
        )
    jobs = [
        (a, s)
        for a, s in itertools.product(
            [*cfg["method"]["arms"], *REFERENCES], cfg["seeds"]
        )
        if (not args.arm or a == args.arm) and (args.seed is None or s == args.seed)
    ]
    if not jobs:
        p.error("No jobs selected")

    def run(i):
        card = cards[i]
        for a, s in jobs[i :: len(cards)]:
            path = location(cfg, a, s)
            cmd = [
                sys.executable,
                "-m",
                "src.cli.pop_fm.distribution.interval_population",
                "--worker",
                "--config",
                args.config,
                "--arm",
                a,
                "--seed",
                str(s),
            ]
            log = Path("logs") / cfg["runtime"]["exp_name"] / f"{a}_{s}.log"
            log.parent.mkdir(exist_ok=True, parents=True)
            print(card, path, flush=True)
            with log.open("a") as f:
                subprocess.run(
                    cmd,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=card),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(run, range(len(cards))))
    if not args.arm and args.seed is None:
        collect(cfg)


if __name__ == "__main__":
    main()
