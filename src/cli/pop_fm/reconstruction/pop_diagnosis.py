"""Shared fits and single-pass evaluations for the three Norman diagnostics."""

from __future__ import annotations

import argparse
import copy
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from src.cli.pop_fm.reconstruction.refine_train import fit
from src.data.benchmarks.poppert_norman import load
from src.data.sampling.norman_sampling import population_loss
from src.data.sampling.training_batches import TrainingBatches
from src.nn.pop_fm.alpha.mlp.variant_019 import build
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def train_signature(cfg, data):
    settings = {
        k: cfg[k]
        for k in (
            "model",
            "train",
            "variant",
            "cells",
            "study",
            "seeds",
            "cache_matrix_on_gpu",
        )
    }
    code = code_id(
        "cli/pop_fm/reconstruction/refine_train.py",
        "data/sampling/training_batches.py",
        "data/benchmarks/poppert_norman.py",
        "data/sampling/norman_sampling.py",
        "nn/pop_fm/alpha/mlp/variant_019.py",
        "nn/pop_fm/alpha/mlp/variant_009.py",
        "nn/pop_fm/alpha/pop_encoder.py",
    )
    return digest([settings, code, digest(data.plan)])


def setup(cfg):
    root = Path(cfg["study"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / "prepare.lock"):
        data = load(cfg["study"], prepare=True)
        key = train_signature(cfg, data)
        val = validation(cfg, data)
        if (root / "study.json").exists():
            if (
                read(root / "study.json")["key"] != key
                or read(root / "plan.json") != data.plan
            ):
                raise ValueError("Shared fit inputs changed")
            np.testing.assert_array_equal(val, np.load(root / "validation.npy"))
        else:
            save_effective_config(
                {
                    k: cfg[k]
                    for k in (
                        "model",
                        "train",
                        "variant",
                        "cells",
                        "study",
                        "seeds",
                        "cache_matrix_on_gpu",
                    )
                },
                root / "training.yaml",
            )
            atomic_json_save(data.plan, root / "plan.json")
            np.save(root / "validation.npy", val)
            atomic_json_save({"key": key, "revision": revision()}, root / "study.json")
        print(
            "Study",
            key,
            "shape",
            data.x.shape,
            "train, valid, test",
            len(data.train),
            len(data.valid),
            len(data.test),
            "controls",
            len(data.train["control"]),
            len(data.c1),
            len(data.c2),
            flush=True,
        )


def validation(cfg, data):
    spec = cfg["train"]
    return TrainingBatches(data, cfg, 1, data.train, data.valid).plan(
        "valid",
        spec["validation_batches"],
        spec["validation_batch_size"],
        spec["validation_seed"],
    )


def model_config(cfg, loss):
    model = copy.deepcopy(cfg)
    model["variant"]["scdfm_mmd_scales"] = cfg["study"]["losses"][loss]
    return model


def worker(cfg, loss, seed, stage, device):
    data = load(cfg["study"])
    root = Path(cfg["study"]["root"])
    key = train_signature(cfg, data)
    if read(root / "study.json")["key"] != key:
        raise ValueError("Mismatched training protocol")
    ident = digest([key, loss, seed])
    dest = root / loss / f"seed_{seed}"
    torch.manual_seed(seed)
    spec = model_config(cfg, loss)
    model = build(spec, data.x.shape[1], device)
    with exclusive(dest / "fit.lock"):
        if not (dest / "fit.json").exists():
            if stage != "train":
                raise RuntimeError(
                    "Missing shared checkpoint. Run --stage train first."
                )
            batches = TrainingBatches(data, cfg, 1, data.train, data.valid)
            fit(
                model,
                batches,
                spec,
                seed,
                dest,
                device,
                ident,
                loss_fn=population_loss,
                monitor=None,
            )
        report = read(dest / "fit.json")
        if report["fingerprint"] != ident:
            raise ValueError("Wrong checkpoint")
        weights = dest / "best.pt"
        meta = {
            "checkpoint": checksum(weights),
            "fingerprint": ident,
            "loss": loss,
            "seed": seed,
            "best_epoch": report["best_epoch"],
        }
        if (dest / "model.json").exists() and read(dest / "model.json") != meta:
            raise ValueError("Checkpoint modified")
        if not (dest / "model.json").exists():
            if stage != "train":
                raise RuntimeError("Checkpoint not verified")
            atomic_json_save(meta, dest / "model.json")
    if stage == "train":
        print(meta, flush=True)
        return
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.requires_grad_(False).eval()
    out = Path("outputs") / cfg["runtime"]["exp_name"] / loss / f"seed_{seed}"
    with exclusive(out / "evaluation.lock"):
        module = experiment(cfg)
        signature = digest([meta, cfg, checksum(Path(module.__file__))])
        if (out / "done.json").exists():
            if read(out / "done.json")["signature"] != signature:
                raise ValueError("Evaluation changed. Use a fresh output directory")
            return
        module.evaluate(cfg, data, model, seed, device, out)
        atomic_json_save(
            dict(meta, revision=revision(), signature=signature), out / "done.json"
        )


def experiment(cfg):
    return import_module("src.evaluation." + cfg["runtime"]["exp_name"])


def collect(cfg):
    root = Path("outputs") / cfg["runtime"]["exp_name"]
    shared = Path(cfg["study"]["root"])
    arms = list(itertools.product(cfg["study"]["losses"], cfg["seeds"]))
    module = experiment(cfg)
    for loss, seed in arms:
        suffix = Path(loss) / f"seed_{seed}"
        meta = read(shared / suffix / "model.json")
        marker = read(root / suffix / "done.json")
        if marker["signature"] != digest([meta, cfg, checksum(Path(module.__file__))]):
            raise ValueError(f"Inconsistent scores for {suffix}")
    save_effective_config(cfg, root / "config.yaml")
    module.summarize(cfg, root, arms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument(
        "--stage",
        choices=("prepare", "train", "evaluate", "report", "all"),
        default="all",
    )
    p.add_argument("--gpus", default="0")
    p.add_argument("--loss", choices=("mk_mmd", "mmd"))
    p.add_argument("--seed", type=int)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None and args.seed not in cfg["seeds"]:
        p.error("Unknown training seed")
    if args.worker:
        torch.set_num_threads(1)
        worker(cfg, args.loss, args.seed, args.stage, torch.device("cuda:0"))
        return
    if args.stage in ("prepare", "all"):
        setup(cfg)
    jobs = [
        (loss, s)
        for s in cfg["seeds"]
        for loss in cfg["study"]["losses"]
        if (not args.loss or loss == args.loss)
        and (args.seed is None or s == args.seed)
    ]
    cards = args.gpus.split(",")
    if len(set(cards)) != len(cards) or not all(c.isdigit() for c in cards):
        p.error("Use comma-separated GPU indices")
    for stage in ("train", "evaluate"):
        if args.stage not in (stage, "all"):
            continue

        def run(item, stage=stage):
            i, card = item
            for loss, s in jobs[i :: len(cards)]:
                exp = cfg["runtime"]["exp_name"]
                path = Path("logs") / exp / f"{stage}_{loss}_{s}.log"
                path.parent.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable,
                    "-m",
                    "src.cli.pop_fm.reconstruction.pop_diagnosis",
                    "--config",
                    args.config,
                    "--stage",
                    stage,
                    "--worker",
                    "--loss",
                    loss,
                    "--seed",
                    str(s),
                ]
                print(stage, loss, s, "GPU", card, path, flush=True)
                with path.open("a") as out:
                    subprocess.run(
                        cmd,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": card},
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )

        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(run, enumerate(cards)))
    if args.stage == "report" or (
        args.stage == "all" and not args.loss and args.seed is None
    ):
        collect(cfg)


if __name__ == "__main__":
    main()
