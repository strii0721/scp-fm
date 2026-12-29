"""Run paired decoder alternatives, never pooling separate input batches."""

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
from src.cli.pop_fm.reconstruction.tune_decoder import tune
from src.data.benchmarks.poppert_norman import load
from src.nn.pop_fm.alpha.mlp.decoder_adjustment import (
    FixedPopulation,
    from_joint,
    weights_id,
)
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read
from src.utils.modules import load_component


def root(cfg):
    return Path("outputs") / cfg["runtime"]["exp_name"]


def destination(cfg, arm, loss, seed):
    base = Path(cfg["tuning"]["shared"]) if arm == "base" else root(cfg) / arm
    return base / loss / f"seed_{seed}"


def verify(cfg, prepare=False):
    data = load(cfg["study"], prepare=prepare)
    if (
        data.plan != read(Path(cfg["study"]["root"]) / "plan.json")
        or len(data.genes) != cfg["gene_dim"]
    ):
        raise ValueError("Wrong held-out cells or features")
    return data


def components(cfg, arm):
    if arm == "base":
        return FixedPopulation, None, None
    if arm != cfg["alternative"]["name"]:
        raise ValueError("Wrong arm")
    mod = load_component(cfg["alternative"]["module"])
    return (
        getattr(mod, "Decoder", FixedPopulation),
        getattr(mod, "penalty", None),
        checksum(Path(mod.__file__)),
    )


def input_id(cfg, arm, loss, seed):
    src = Path(cfg["study"]["root"]) / loss / f"seed_{seed}"
    marker = read(src / "model.json")
    if (
        marker["seed"] != seed
        or marker["loss"] != loss
        or marker["checkpoint"] != weights_id(src)
    ):
        raise ValueError("Inconsistent source weights")
    cls, aux, module_id = components(cfg, arm)
    settings = {
        k: cfg[k]
        for k in ["study", "model", "variant", "gene_dim", "train", "tuning", "cells"]
    }
    code = code_id(
        "cli/pop_fm/reconstruction/tune_decoder.py",
        "nn/pop_fm/alpha/mlp/decoder_adjustment.py",
        "nn/pop_fm/alpha/mlp/variant_009.py",
        "nn/pop_fm/alpha/mlp/variant_019.py",
        "data/sampling/training_batches.py",
    )
    return digest([settings, code, arm, marker, module_id]), src, cls, aux, marker


def run_one(cfg, arm, loss, seed, stage, device):
    data = verify(cfg)
    torch.manual_seed(seed)
    token, src, cls, aux, marker = input_id(cfg, arm, loss, seed)
    path = destination(cfg, arm, loss, seed)
    with exclusive(path / "job.lock"):
        fp = path / "final.pt"
        model = from_joint(cfg, src, loss, device, cls)
        if not (path / "fit.json").is_file():
            if stage not in ("all", "train"):
                raise RuntimeError(f"Unfinished fit {path}")
            print(path, token, marker, flush=True)
            tune(model, data, cfg, seed, path, device, token, aux=aux)
            atomic_json_save(
                {
                    "identity": token,
                    "checkpoint": checksum(fp),
                    "initial": marker,
                    "revision": revision(),
                },
                path / "fit.json",
            )
        fit = read(path / "fit.json")
        if fit["identity"] != token or checksum(fp) != fit["checkpoint"]:
            raise RuntimeError(
                "Existing fit does not match the requested configuration"
            )
        if stage == "train":
            return
        from src.evaluation.pop_fm.reconstruction.decoder_benchmark import (
            evaluate,
            reference,
            score_key,
        )

        key = score_key(cfg, fit)
        reference(cfg, data, device)
        if (path / "score.json").exists():
            if read(path / "score.json")["identity"] != key:
                raise RuntimeError("Existing scores used a different protocol")
            return
        state = torch.load(fp, map_location=device, weights_only=True)
        for k, v in model.state_dict().items():
            if (k.startswith("encoder.") or k in ("wp", "bp")) and not torch.equal(
                v, state[k]
            ):
                raise RuntimeError("Frozen population path changed")
        model.load_state_dict(state)
        model.requires_grad_(False).eval()
        evaluate(cfg, data, model, seed, device, path)
        atomic_json_save(
            {"identity": key, "fit": fit, "revision": revision()}, path / "score.json"
        )


def collect(cfg):
    from src.evaluation.pop_fm.reconstruction.decoder_benchmark import report, score_key

    arms = ["base", cfg["alternative"]["name"]]
    records = {}
    for a, l, s in itertools.product(arms, cfg["study"]["losses"], cfg["seeds"]):
        folder = destination(cfg, a, l, s)
        score = read(folder / "score.json")
        if score["fit"]["identity"] != input_id(cfg, a, l, s)[0] or score[
            "identity"
        ] != score_key(cfg, score["fit"]):
            raise ValueError(f"Mismatched provenance in {folder}")
        records[a, l, s] = folder
    report(cfg, root(cfg), records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--gpus", default="0")
    p.add_argument(
        "--stage",
        choices=["all", "prepare", "train", "evaluate", "report"],
        default="all",
    )
    p.add_argument("--arm")
    p.add_argument("--loss", choices=["mmd", "mk_mmd"])
    p.add_argument("--seed", type=int)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.worker:
        run_one(cfg, args.arm, args.loss, args.seed, args.stage, torch.device("cuda:0"))
        return
    home = root(cfg)
    home.mkdir(parents=True, exist_ok=True)
    with exclusive(home / "prepare.lock"):
        verify(cfg, prepare=True)
        if (home / "config.yaml").exists() and load_config(home / "config.yaml") != cfg:
            raise ValueError("Configuration changed")
        save_effective_config(cfg, home / "config.yaml")
    if args.stage == "prepare":
        return
    if args.stage == "report":
        return collect(cfg)
    cards = args.gpus.split(",")
    if len(set(cards)) != len(cards) or any(not i.isdecimal() for i in cards):
        p.error("Specify distinct GPU numbers")
    arms = ["base", cfg["alternative"]["name"]]
    jobs = [
        (a, l, s)
        for l, s, a in itertools.product(cfg["study"]["losses"], cfg["seeds"], arms)
        if (not args.arm or a == args.arm)
        and (not args.loss or args.loss == l)
        and (args.seed is None or s == args.seed)
    ]
    if not jobs:
        p.error("No matching experiment")

    def run(i):
        card = cards[i]
        for a, l, s in jobs[i :: len(cards)]:
            cmd = [
                sys.executable,
                "-m",
                "src.cli.pop_fm.reconstruction.decoder_benchmark",
                "--config",
                args.config,
                "--worker",
                "--arm",
                a,
                "--loss",
                l,
                "--seed",
                str(s),
                "--stage",
                args.stage,
            ]
            log = (
                Path("logs")
                / cfg["runtime"]["exp_name"]
                / f"{args.stage}_{a}_{l}_{s}.log"
            )
            log.parent.mkdir(parents=True, exist_ok=True)
            print(card, log, flush=True)
            with log.open("a") as f:
                subprocess.run(
                    cmd,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=card),
                )

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run, range(len(cards))))
    if (
        args.stage == "all"
        and args.arm is None
        and args.loss is None
        and args.seed is None
    ):
        collect(cfg)


if __name__ == "__main__":
    main()
