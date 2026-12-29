"""Run the registered fixed-split Pop-FM experiments in separate worktrees."""

import argparse
import importlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

from src.cli.pop_fm.reconstruction.refine_train import fit
from src.data.pop_fm.refine import RefineData
from src.evaluation.pop_fm.refine_scores import evaluate, summarize
from src.preprocess.pop_fm.cache import digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.io import atomic_json_save


def run_seed(module, cfg, data, seed, out, device, signature):
    dest = out / "runs" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = module.build(cfg, seed, device, data)
    source = getattr(model, "encoder_source", None)
    encoder_hash = checksum(source) if source else None
    identity = digest([signature, seed, encoder_hash])
    if (dest / "done.json").exists():
        done = json.loads((dest / "done.json").read_text())
        if done["identity"] != identity:
            raise ValueError("Seed or frozen encoder changed")
        return
    if not (dest / "fit.json").exists():
        fit(model, data, cfg, seed, dest, device, identity)
    report = json.loads((dest / "fit.json").read_text())
    if report["fingerprint"] != identity:
        raise ValueError("Incompatible fitted model")
    weights = dest / "best.pt"
    params = torch.load(weights, map_location="cpu", weights_only=True)
    if source:
        baseline = torch.load(source, map_location="cpu", weights_only=True)
        for key, value in baseline.items():
            if key.startswith("encoder.") and not torch.equal(value, params[key]):
                raise ValueError("Frozen encoder changed")
    model.load_state_dict(params)
    scores = evaluate(model, data, cfg, seed, dest, device)
    atomic_json_save(
        dict(
            **report,
            identity=identity,
            encoder_sha256=encoder_hash,
            checkpoint=checksum(weights),
            scores=scores,
            experiment_id=signature,
        ),
        dest / "done.json",
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--stage", choices=["all", "prepare", "run", "summary"], default="all"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    name, out, log = resolve_exp_dirs(cfg)
    seeds = cfg["shared"]["seeds"]
    cards = args.gpus.split(",")
    if not all(x.isdigit() for x in cards):
        parser.error("Use comma-separated device indices")
    if args.stage == "run" and args.seed not in seeds:
        parser.error("Missing or invalid training seed")
    os.environ["CUDA_VISIBLE_DEVICES"] = cards[0]
    device = torch.device("cuda:0")
    module = importlib.import_module("src.nn.pop_fm.alpha.mlp.variant_" + name.split("_")[1])
    prepare = args.stage in ("all", "prepare")
    data = RefineData(cfg, verify=prepare)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    signature = digest([cfg, revision, data.references_id])
    stamp = out / "prepared.json"
    if prepare:
        with exclusive(out / ".prepare.lock"):
            if not stamp.exists():
                spec = cfg["train"]
                val = data.plan(
                    "valid",
                    spec["validation_batches"],
                    spec["batch_size"],
                    spec["validation_seed"],
                )
                np.save(out / "validation.npy", val)
                save_effective_config(cfg, out / "config.yaml")
                if hasattr(module, "prepare"):
                    module.prepare(cfg, data, device)
                atomic_json_save(
                    {
                        "fingerprint": signature,
                        "revision": revision,
                        "data_id": data.data_id,
                        "references_id": data.references_id,
                        "draws_id": data.draws_id,
                        "validation_hash": checksum(out / "validation.npy"),
                    },
                    stamp,
                )
    record = json.loads(stamp.read_text())
    if (
        record["fingerprint"] != signature
        or checksum(out / "validation.npy") != record["validation_hash"]
    ):
        raise ValueError("Configuration, validation inputs or implementation changed")
    print(name, revision, args.stage, flush=True)
    if args.stage == "run":
        with exclusive(out / f".seed-{args.seed}.lock"):
            run_seed(module, cfg, data, args.seed, out, device, signature)
    if args.stage == "all":
        processes = []
        for i, seed in enumerate(seeds):
            card = cards[i % len(cards)]
            with (log / f"seed_{seed}.log").open("a") as handle:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "src.cli.pop_fm.reconstruction.refine",
                        "--config",
                        args.config,
                        "--stage",
                        "run",
                        "--gpus",
                        card,
                        "--seed",
                        str(seed),
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": card},
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            print(f"seed={seed} GPU={card} pid={proc.pid}", flush=True)
            processes.append(proc)
        exits = [proc.wait() for proc in processes]
        if any(exits):
            raise RuntimeError(f"Check per-seed logs: {exits}")
    if args.stage in ("all", "summary"):
        summarize(data, cfg, out, signature)


if __name__ == "__main__":
    main()
