"""Run the pooled protocol against a verified registered split and training plan."""

import argparse
import os
import shutil
from pathlib import Path

import torch

from src.cli import reconstruction as base
from src.cli.preprocess import digest, exclusive
from src.cli.refine_train import fit
from src.data.norman_sampling import population_loss
from src.nn.variant_019 import build
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config
from src.utils.io import atomic_json_save


def load_population(cfg, source, split):
    stamp = base._read(source / "prepared.json")
    if digest([cfg, stamp["revision"]]) != stamp["signature"]:
        raise ValueError("Source experiment configuration changed")
    folder = source / f"split_{split}"
    expected = stamp["plans"][str(split)]
    if digest(base._read(folder / "plan.json")) != expected:
        raise ValueError("Modified source plan")
    from src.data import poppert as dataset

    pop = base._load(cfg, split, dataset)
    if base._plan(pop, cfg, folder, stamp["signature"]) != expected:
        raise ValueError("Different split or validation plan")
    return pop, expected


def get_model(cfg, pop, seed, plan, source, dest, policy, device, train):
    identity = digest([plan, seed])
    torch.manual_seed(seed)
    model = build(cfg, pop.data.x.shape[1], device)
    rel = Path(f"split_{pop.split}") / "runs" / f"seed_{seed}"
    folder = dest / rel
    folder.mkdir(parents=True, exist_ok=True)
    if policy == "restore":
        prior = source / rel
        record = base._read(prior / "done.json")
        if record["identity"] != identity or record["checkpoint"] != checksum(
            prior / "best.pt"
        ):
            raise ValueError("Mismatched original model or weights")
        weights = prior / "best.pt"
    elif policy == "retrain":
        prior = folder
        weights = folder / "best.pt"
        if train and not (folder / "fit.json").exists():
            valid = source / rel.parent.parent / "validation.npy"
            with exclusive(folder.parent.parent / ".validation.lock"):
                copied = folder.parent.parent / "validation.npy"
                if not copied.exists():
                    shutil.copyfile(valid, copied)
                if checksum(copied) != checksum(valid):
                    raise ValueError("Different fixed validation populations")
            fit(
                model,
                pop,
                cfg,
                seed,
                folder,
                device,
                identity,
                loss_fn=population_loss,
                monitor=None,
            )
    else:
        raise ValueError("Expected restore or retrain")
    trained = base._read(prior / "fit.json")
    if trained["fingerprint"] != identity:
        raise ValueError("Model does not belong to this split and seed")
    sha = checksum(weights)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    receipt = {
        "plan": plan,
        "seed": seed,
        "split": pop.split,
        "checkpoint": sha,
        "source": policy,
        "best_epoch": trained["best_epoch"],
    }
    marker = folder / "model.json"
    if marker.exists() and base._read(marker) != receipt:
        raise ValueError("Weights or registered model changed")
    if not marker.exists():
        atomic_json_save(receipt, marker)
    return model.eval(), receipt


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-input", action="store_true")
    parser.add_argument("--config", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--stage", choices=("train", "run", "summary"), required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--split", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg, spec = load_config(args.config), load_config(args.protocol)
    if spec["benchmark"] != cfg["benchmark"] or cfg["cells"] != 128:
        parser.error("Wrong benchmark or population size")
    cfg_root = cfg["runtime"]
    source = Path(cfg_root["output_root"]) / cfg_root["exp_name"]
    dest = source.parent / "pooled" / source.name
    pool_root = dest
    if args.full_input:
        if source.name != "mk_mmd" or args.stage == "train":
            parser.error("Full input requires the fitted multi-kernel model")
        spec = dict(spec, full_input=True)
        dest = source.parent / "full_input" / source.name
    if args.stage == "summary":
        from src.cli.pooled_scores import summarize

        return summarize(cfg, spec, source, dest)
    if (
        args.seed not in cfg["seeds"]
        or args.split not in cfg[cfg["benchmark"]]["splits"]
    ):
        parser.error("Specify a registered --seed and --split")
    if not args.gpus.isdecimal():
        parser.error("Use one GPU per worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device("cuda:0")
    pop, plan = load_population(cfg, source, args.split)
    folder = dest / f"split_{args.split}" / "runs" / f"seed_{args.seed}"
    with exclusive(folder / ".worker.lock"):
        model, meta = get_model(
            cfg,
            pop,
            args.seed,
            plan,
            source,
            pool_root,
            spec["checkpoints"],
            device,
            args.stage == "train",
        )
        if args.full_input:
            rel = folder.relative_to(dest)
            paired = base._read(pool_root / rel / "done.json")
            if any(paired.get(k) != v for k, v in meta.items()) or paired[
                "protocol"
            ] != load_config(args.protocol):
                raise ValueError("Different fitted model or evaluation protocol")
            atomic_json_save(meta, folder / "model.json")
        if args.stage == "run":
            from src.cli.pooled_scores import run

            run(cfg, spec, pop, model, device, meta, folder)
    print(
        "Finished", args.stage, cfg_root["exp_name"], args.split, args.seed, flush=True
    )


if __name__ == "__main__":
    main()
