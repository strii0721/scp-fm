"""Prepare one fixed split, fit each loss independently, and replay paired trials."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import subprocess
import torch

from src.cli.preprocess import digest, exclusive, code_id
from src.cli.refine_train import fit
from src.data.registered import Population, read
from src.nn.population_loss import population_loss
from src.nn.variant_019 import build
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config
from src.utils.io import atomic_json_save


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def identity(pop, loss, seed):
    files = [
        "data/registered.py",
        "nn/population_loss.py",
        "nn/variant_009.py",
        "nn/variant_019.py",
        "nn/pop_encoder.py",
        "cli/refine_train.py",
    ]
    return digest([pop.identity, pop.cfg, loss, seed, code_id(*files)])


def load_model(pop, loss, seed, root, device, training=False):
    cfg = pop.cfg
    folder = root / loss / f"split_{pop.split}" / "runs" / f"seed_{seed}"
    key = identity(pop, loss, seed)
    variant = dict(cfg["variant"])
    if loss == "mk_mmd":
        variant["scdfm_mmd_scales"] = cfg["multi_kernel_scales"]
    elif "scdfm_mmd_scales" in variant:
        raise ValueError("Single kernel must not set multiple bandwidths")
    torch.manual_seed(seed)
    model = build(dict(cfg, variant=variant), len(pop.genes), device)
    if training:
        with exclusive(folder / ".fit.lock"):
            if not (folder / "fit.json").exists():
                v = folder.parent.parent / "validation.npy"
                with exclusive(v.with_suffix(".lock")):
                    if not v.exists():
                        import numpy as np

                        np.save(v, pop.validation)
                fit(
                    model,
                    pop,
                    cfg,
                    seed,
                    folder,
                    device,
                    key,
                    loss_fn=population_loss,
                    monitor=None,
                )
    report = read(folder / "fit.json")
    if report["fingerprint"] != key:
        raise ValueError("Wrong checkpoint or population")
    checkpoint = folder / "best.pt"
    record = dict(
        loss=loss,
        split=pop.split,
        seed=seed,
        identity=key,
        checkpoint=checksum(checkpoint),
        epoch=report["best_epoch"],
    )
    path = folder / "model.json"
    if path.exists():
        if read(path) != record:
            raise ValueError("Weights no longer match the fitted model")
    elif training:
        atomic_json_save(record, path)
        atomic_json_save(
            dict(revision=revision(), settings=variant), folder / "training.json"
        )
    else:
        raise ValueError("No verified model available")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model.eval(), record


def prepare(cfg, out):
    with exclusive(out / ".prepare.lock"):
        if (out / "prepared.json").exists() and read(out / "prepared.json")[
            "config"
        ] != digest(cfg):
            raise ValueError("Use an empty directory for a new registration")
        source = import_module("src.data." + cfg["benchmark"])
        plans = source.prepare(cfg, out)
        if set(plans) != set(cfg["datasets"]):
            raise ValueError("Incomplete split registration")
        atomic_json_save(cfg, out / "config.json")
        atomic_json_save(
            dict(revision=revision(), config=digest(cfg), plans=plans),
            out / "prepared.json",
        )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument(
        "--stage",
        choices=("prepare", "train", "score", "sampled", "summary", "replay", "verify"),
        required=True,
    )
    p.add_argument("--loss", choices=("mmd", "mk_mmd"))
    p.add_argument("--full-input", action="store_true")
    p.add_argument("--gpus", default="0")
    p.add_argument("--split", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--round", type=int)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    cfg = load_config(args.config)
    rt = cfg["runtime"]
    root = Path(rt["output_root"]) / rt["exp_name"]
    if args.stage == "prepare":
        return prepare(cfg, root)
    if args.stage == "summary":
        from src.cli.score_populations import summarize

        return summarize(cfg, root)
    if not args.gpus.isdecimal() or args.split not in cfg["datasets"]:
        p.error("Use one GPU and a registered split")
    if args.full_input and (
        args.loss != "mk_mmd" or args.stage not in ("score", "replay", "verify")
    ):
        p.error("All-cell input is only registered for multi-kernel inference")
    if args.stage != "sampled" and (args.seed not in cfg["seeds"] or not args.loss):
        p.error("Both --seed and --loss are required for fitted models")
    if args.stage == "sampled" and (args.seed is not None or args.loss):
        p.error("The reference sample is shared by both losses and all seeds")
    if args.stage == "replay" and (
        args.round not in range(cfg["evaluation"]["rounds"]) or not args.export
    ):
        p.error("Replay needs --round and a new --export directory")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device("cuda:0")
    pop = Population(cfg, root, args.split)
    model = record = None
    if args.stage != "sampled":
        model, record = load_model(
            pop, args.loss, args.seed, root, device, args.stage == "train"
        )
        if args.stage == "train":
            print(record, flush=True)
            return
    if args.stage == "verify":
        from src.cli.verify_populations import verify

        return verify(pop, model, record, args, root, device)
    from src.cli.score_populations import score

    score(pop, model, record, args, root, device)


if __name__ == "__main__":
    main()
