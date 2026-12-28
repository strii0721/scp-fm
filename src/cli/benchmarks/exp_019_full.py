"""Multi-kernel EXP_019 paired evaluation and checkpoint-only full-input inference."""

import argparse
import copy
import csv
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.cli.benchmarks import exp_019 as base
from src.data.sampling.full_input import reconstruct_full
from src.data.sampling.pooled_sampling import save_output
from src.preprocess.pop_fm.cache import digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config
from src.utils.io import atomic_json_save

ARMS = ("pop", "single_batch")


def _full_population(pop):
    """Change only encoder input rows, preserving condition order and noise indices."""
    result = copy.copy(pop)
    result.inputs = [
        {name: pop.data.test[name] for name in draw} for draw in pop.inputs
    ]
    return result


def _source_plan(source, stamp, split):
    key = stamp["plans"][str(split)]
    plan = base._read(source / f"split_{split}" / "plan.json")
    if digest(plan) != key or plan["signature"] != stamp["signature"]:
        raise ValueError("Modified EXP_019 sampling plan")
    return key, plan


def _inference_weights(source, out, split, seed, key):
    """Prefer the paired model, falling back to a completed original run."""
    relative = Path(f"split_{split}") / "runs" / f"seed_{seed}"
    for root, receipt in ((out, "model.json"), (source, "done.json")):
        folder = root / relative
        weights = folder / "best.pt"
        if not weights.is_file():
            continue
        record = base._read(folder / receipt)
        identity = digest([key, seed])
        if record["identity"] != identity or record["checkpoint"] != checksum(weights):
            raise ValueError(f"Modified or incompatible model in {folder}")
        return weights, record["checkpoint"]
    raise FileNotFoundError(f"No EXP_019 multi-kernel checkpoint for {relative}")


def infer(
    cfg,
    source,
    out,
    stamp,
    split,
    seed,
    device,
    *,
    output_cells,
    round_id=0,
    condition=None,
):
    """Export one round without fitting a model or changing benchmark results."""
    if type(round_id) is not int or round_id < 0:
        raise ValueError("Expected a nonnegative round index")
    if output_cells != "observed" and (
        type(output_cells) is not int or output_cells < 1
    ):
        raise ValueError("Expected a positive output count or 'observed'")
    key, registered = _source_plan(source, stamp, split)
    weights, checkpoint = _inference_weights(source, out, split, seed, key)
    # The cache fingerprint includes split assignments and the gene list. Full
    # inference needs neither a training plan nor the validation draw arrays.
    root = Path(cfg["runtime"]["dataset_root"])
    data = base.load_split(root, split, cfg["norman"])
    if (
        data.fingerprint != registered["data"]
        or registered["split"] != split
        or data.x.shape[1] != registered["model_genes"]
        or {k: len(rows) for k, rows in data.test.items()} != registered["test_sizes"]
    ):
        raise ValueError("Different EXP_019 inputs")
    pop = SimpleNamespace(data=data, split=split)
    labels = sorted(data.test)
    if condition is not None and condition not in labels:
        raise ValueError(f"Unknown test condition: {condition}")
    scope = "all" if condition is None else f"condition_{labels.index(condition)}"
    dest = (
        out
        / "inference"
        / f"split_{split}"
        / f"seed_{seed}"
        / scope
        / f"cells_{output_cells}"
        / f"round_{round_id:02d}"
    )
    job = {
        "plan": key,
        "checkpoint": checkpoint,
        "split": split,
        "seed": seed,
        "round": round_id,
        "condition": condition,
        "output_cells": output_cells,
    }
    target = dest / "reconstructed.npz"
    marker = dest / "done.json"
    with exclusive(dest / ".infer.lock"):
        if marker.exists():
            saved = base._read(marker)
            if saved["job"] != job or saved["sha256"] != checksum(target):
                raise ValueError(f"Modified or incompatible inference result in {dest}")
            return target
        model = base.build(cfg, pop.data.x.shape[1], device)
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        values, plan = reconstruct_full(
            model,
            pop,
            None,
            seed,
            cfg["evaluation"]["seed"],
            round_id,
            device,
            output_cells=output_cells,
            condition=condition,
        )
        save_output(target, values, plan)
        atomic_json_save({"job": job, "sha256": checksum(target)}, marker)
    return target


def _train(cfg, pop, seed, dest, key, device):
    """Use the original model, RNG, validation and checkpoint-selection logic."""
    identity = digest([key, seed])
    torch.manual_seed(seed)
    model = base.build(cfg, pop.data.x.shape[1], device)
    if not (dest / "fit.json").exists():
        base.fit(
            model,
            pop,
            cfg,
            seed,
            dest,
            device,
            identity,
            loss_fn=base.population_loss,
            monitor=None,
        )
    trained = base._read(dest / "fit.json")
    if trained["fingerprint"] != identity:
        raise ValueError("Incompatible fitted model")
    weights = dest / "best.pt"
    receipt = {
        "identity": identity,
        "checkpoint": checksum(weights),
        "best_epoch": trained["best_epoch"],
    }
    marker = dest / "model.json"
    if marker.exists() and base._read(marker) != receipt:
        raise ValueError("Modified fitted model")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    atomic_json_save(receipt, marker)
    return model, receipt


def run(cfg, source, out, stamp, split, seed, device, *, train_only=False):
    key, _ = _source_plan(source, stamp, split)
    pop = base._load(cfg, split)
    folder = out / f"split_{split}"
    # Rebuild the plan in the isolated output directory, never in the source tree.
    with exclusive(folder / ".plan.lock"):
        if base._plan(pop, cfg, folder, stamp["signature"]) != key:
            raise ValueError("Different EXP_019 inputs")
        np.testing.assert_array_equal(
            np.load(source / f"split_{split}" / "validation.npy"),
            np.load(folder / "validation.npy"),
        )
    dest = folder / "runs" / f"seed_{seed}"
    with exclusive(dest / ".worker.lock"):
        model, receipt = _train(cfg, pop, seed, dest, key, device)
        if train_only:
            return
        for name, inputs in (("single_batch", pop), ("pop", _full_population(pop))):
            print(f"split={split} seed={seed} input={name}", flush=True)
            result = base.evaluate_rounds(
                inputs, cfg, dest / name, digest([receipt, name]), seed, model, device
            )
            atomic_json_save(result, dest / name / "done.json")


def _read_result(cfg, path, split, seed, identity):
    done = base._read(path / "done.json")
    if (done["split"], done["seed"], done["identity"]) != (split, seed, identity):
        raise ValueError(f"Unexpected model or input in {path}")
    rounds = done["rounds"]
    if len(rounds) != cfg["evaluation"]["rounds"]:
        raise ValueError(f"Incomplete evaluation in {path}")
    for r, rec in enumerate(rounds):
        folder = path / f"round_{r:02d}"
        if (
            rec["round"] != r
            or rec["identity"] != digest([identity, r])
            or rec != base._read(folder / "done.json")
            or base._artifacts(folder, seed is not None) != rec["artifacts"]
            or base._read(folder / "coverage.json")["total"] != 37
        ):
            raise ValueError(f"Missing or inconsistent results in {folder}")
    if base._average([r["scores"] for r in rounds]) != done["scores"]:
        raise ValueError(f"Incorrect round average in {path}")
    return done


def summarize(cfg, source, out, stamp):
    """Average rounds, then training seeds, then splits. Count measured X once."""
    means = {name: [] for name in (*ARMS, "sampled")}
    rows = []
    for split in cfg["norman"]["splits"]:
        key, _ = _source_plan(source, stamp, split)
        folder = out / f"split_{split}"
        if digest(base._read(folder / "plan.json")) != key:
            raise ValueError("Different EXP_019 sampling plan")
        measured = source / f"split_{split}" / "sampled"
        jobs = [("sampled", None, measured, digest([key, None]))]
        for seed in cfg["seeds"]:
            dest = folder / "runs" / f"seed_{seed}"
            receipt = base._read(dest / "model.json")
            if receipt["identity"] != digest([key, seed]) or receipt[
                "checkpoint"
            ] != checksum(dest / "best.pt"):
                raise ValueError(f"Modified checkpoint in {dest}")
            for name in ARMS:
                jobs.append((name, seed, dest / name, digest([receipt, name])))
        scores = {name: [] for name in means}
        for name, seed, path, identity in jobs:
            done = _read_result(cfg, path, split, seed, identity)
            scores[name].append(done["scores"])
            for rec in done["rounds"]:
                rows.append(
                    [
                        name,
                        split,
                        seed,
                        rec["round"],
                        rec["valid_de"],
                        *(rec["scores"][k] for k in base.METRICS),
                    ]
                )
        for name, values in scores.items():
            means[name].append(base._average(values))
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    result = {name: base._average(values) for name, values in means.items()}
    table = summary / "scores.csv"
    with table.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "split", "seed", "round", "valid_de", *base.METRICS])
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)
    atomic_json_save(result, summary / "mean.json")
    print("EXP_019 full input", result, flush=True)
    return result


def _count(value):
    if value == "observed":
        return value
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("Choose a positive cell count or 'observed'")
    return int(value)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage", choices=("train", "run", "summary", "infer"), required=True
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", type=int)
    parser.add_argument(
        "--output-cells",
        type=_count,
        metavar="M",
        help="infer only: positive count per condition or 'observed' (default: 128)",
    )
    parser.add_argument(
        "--condition", help="infer only: one test label (default: all conditions)"
    )
    parser.add_argument(
        "--round", type=int, help="infer only: zero-based noise round (default: 0)"
    )
    args = parser.parse_args()
    if args.stage != "infer" and any(
        x is not None for x in (args.output_cells, args.condition, args.round)
    ):
        parser.error("--output-cells, --condition and --round require --stage infer")
    if args.round is not None and args.round < 0:
        parser.error("--round must be nonnegative")
    cfg = load_config(args.config)
    rt = cfg["runtime"]
    if (
        rt["exp_name"] != "exp_019/mk_mmd"
        or cfg["variant"].get("scdfm_mmd_scales") != [0.5, 1, 2, 4]
        or cfg["cells"] != 128
        or cfg["norman"]["eval_genes"] != 1000
        or cfg["norman"]["splits"] != list(range(5))
        or cfg["seeds"] != [17, 43, 89]
        or cfg["evaluation"]["rounds"] != 10
    ):
        parser.error("Expected the registered multi-kernel EXP_019 configuration")
    source = Path(rt["output_root"]) / rt["exp_name"]
    out = source.parent / "full_input" / source.name
    stamp = base._read(source / "prepared.json")
    if digest([cfg, stamp["revision"]]) != stamp["signature"]:
        raise ValueError("Different registered configuration")
    if args.stage == "summary":
        if args.split is not None or args.seed is not None:
            parser.error("summary covers all splits and seeds")
        summarize(cfg, source, out, stamp)
        return
    if (
        not args.gpus.isdecimal()
        or args.split not in cfg["norman"]["splits"]
        or args.seed not in cfg["seeds"]
    ):
        parser.error("Specify one GPU and a registered split and seed")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if args.stage == "infer":
        path = infer(
            cfg,
            source,
            out,
            stamp,
            args.split,
            args.seed,
            torch.device("cuda:0"),
            output_cells=cfg["cells"]
            if args.output_cells is None
            else args.output_cells,
            condition=args.condition,
            round_id=args.round or 0,
        )
        print(path, flush=True)
        return
    run(
        cfg,
        source,
        out,
        stamp,
        args.split,
        args.seed,
        torch.device("cuda:0"),
        train_only=args.stage == "train",
    )


if __name__ == "__main__":
    main()
