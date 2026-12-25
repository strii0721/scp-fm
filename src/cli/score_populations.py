"""Evaluate real samples and fixed-checkpoint reconstructions on identical test conditions."""

import csv
import hashlib
import subprocess
from importlib import import_module

import numpy as np
import torch

from src.cli.preprocess import digest, exclusive
from src.data.registered import read
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def arm_name(args):
    return "full" if args.full_input else (args.loss or "sampled")


def folder_for(root, split, arm, seed):
    return (
        root
        / "evaluation"
        / f"split_{split}"
        / arm
        / ("shared" if seed is None else f"seed_{seed}")
    )


@torch.inference_mode()
def generate(pop, model, seed, r, full, device):
    ev = pop.cfg["evaluation"]
    output_count = ev["full_cells"] if full else pop.cells
    inputs = pop.test if full else pop.inputs[r]
    # draw keys are independent of input mode and of training loss
    for j, key in enumerate(sorted(inputs)):
        idx = inputs[key]
        x = torch.from_numpy(pop.x[idx]).to(device).unsqueeze(0)
        rng = np.random.default_rng([ev["seed"], 1, pop.split, seed, r, j])
        z = rng.standard_normal((1, output_count, len(pop.genes)), dtype=np.float32)
        y = model(x, torch.from_numpy(z).to(device))
        if y.shape != z.shape:
            raise ValueError("Wrong prediction dimensions")
        values = y[0].cpu().numpy()
        if not np.isfinite(values).all() or values.min() < 0:
            raise ValueError(f"Non-finite or negative prediction for {key}")
        yield key, values


def cell_digest(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values))).hexdigest()


def check_record(directory, tag):
    record = read(directory / "done.json")
    if record["identity"] != tag:
        raise ValueError(f"Different settings in {directory}")
    for k, h in record["hashes"].items():
        if checksum(directory / k) != h:
            raise ValueError(f"Changed artifact: {directory / k}")
    return record


def score(pop, model, record, args, root, device):
    evaluator = import_module("src.evaluation." + pop.cfg["benchmark"])
    arm = arm_name(args)
    path = folder_for(root, pop.split, arm, args.seed)
    runs = (
        range(pop.cfg["evaluation"]["rounds"])
        if args.stage != "replay"
        else [args.round]
    )
    meta = {"plan": pop.identity, "arm": arm, "model": record}
    if args.stage == "replay":
        args.export.mkdir(exist_ok=False, parents=True)
    with exclusive(path / ".score.lock"):
        for r in runs:
            folder = path / f"round_{r:02d}"
            folder.mkdir(exist_ok=True, parents=True)
            key = digest([meta, r])
            if (folder / "done.json").exists():
                check_record(folder, key)
                if args.stage != "replay":
                    continue
            elif args.stage == "replay":
                raise ValueError("Only completed rounds can be replayed")
            if model is None:
                groups = {k: pop.x[v] for k, v in pop.inputs[r].items()}
            else:
                groups = dict(
                    generate(pop, model, args.seed, r, args.full_input, device)
                )
            manifest = {k: [len(v), cell_digest(v)] for k, v in groups.items()}
            if args.stage == "replay":
                if manifest != read(folder / "cells.json"):
                    raise ValueError(
                        "Prediction hash differs, check hardware and runtime versions"
                    )
                for j, (label, block) in enumerate(groups.items()):
                    np.save(args.export / f"{j:05d}.npy", block)
                atomic_json_save(manifest, args.export / "cells.json")
                return
            atomic_json_save(manifest, folder / "cells.json")
            result = evaluator.evaluate(pop, groups, folder, r, arm)
            del groups
            files = {
                str(p.relative_to(folder)): checksum(p)
                for p in folder.rglob("*")
                if p.is_file()
                and p.suffix in (".csv", ".json")
                and p.name != "done.json"
            }
            atomic_json_save(
                dict(identity=key, round=r, hashes=files, **result),
                folder / "done.json",
            )
            print("scored", pop.split, arm, args.seed, r, result["scores"], flush=True)
        atomic_json_save(
            dict(
                **meta,
                revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            ),
            path / "done.json",
        )


def mean(items):
    if isinstance(items[0], dict):
        if any(set(a) != set(items[0]) for a in items):
            raise ValueError("Inconsistent metric names")
        return {k: mean([x[k] for x in items]) for k in items[0]}
    if not np.isfinite(items).all():
        raise ValueError("Undefined metric")
    return float(np.mean(items, dtype=np.float64))


def summarize(cfg, root):
    report = {}
    table = []
    split_ids = read(root / "prepared.json")
    if split_ids["config"] != digest(cfg):
        raise ValueError("Configuration changed")
    for split in cfg["datasets"]:
        split_plan = read(root / f"split_{split}" / "plan.json")
        plan = split_ids["plans"][str(split)]
        if digest(split_plan) != plan:
            raise ValueError("Data split changed")
        result = {}
        for arm in ["full", "mk_mmd", "mmd", "sampled"]:
            seeds = []
            for seed in cfg["seeds"] if arm != "sampled" else [None]:
                p = folder_for(root, split, arm, seed)
                meta = read(p / "done.json")
                meta.pop("revision")
                if meta["plan"] != plan or meta["arm"] != arm:
                    raise ValueError("Wrong score identity")
                if seed is not None:
                    loss = "mk_mmd" if arm == "full" else arm
                    run = root / loss / f"split_{split}" / "runs" / f"seed_{seed}"
                    if (
                        meta["model"] != read(run / "model.json")
                        or checksum(run / "best.pt") != meta["model"]["checkpoint"]
                    ):
                        raise ValueError("Unpaired checkpoint")
                values = []
                for r in range(cfg["evaluation"]["rounds"]):
                    sub = p / f"round_{r:02d}"
                    row = check_record(sub, digest([meta, r]))
                    manifest = read(sub / "cells.json")
                    expected = (
                        cfg["evaluation"]["full_cells"]
                        if arm == "full"
                        else cfg["cells"]
                    )
                    if set(manifest) != set(split_plan["labels"]) or any(
                        manifest[k][0]
                        != (
                            len(split_plan["inputs"][r][i])
                            if arm == "sampled"
                            else expected
                        )
                        for i, k in enumerate(split_plan["labels"])
                    ):
                        raise ValueError(
                            "Missing conditions or incorrect candidate count"
                        )
                    item = {
                        k: row[k]
                        for k in ("scores", "matched", "official", "matched_official")
                        if k in row
                    }
                    values.append(item)
                    for group, scores in item.items():
                        table.append(
                            dict(
                                split=split,
                                arm=arm,
                                seed=seed,
                                round=r,
                                protocol=group,
                                **scores,
                            )
                        )
                seeds.append(mean(values))
            result[arm] = mean(seeds)
        report[str(split)] = result
    out = root / "summary"
    out.mkdir(exist_ok=True)
    with (out / "rounds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    atomic_json_save(report, out / "by_split.json")
    final = (
        mean(list(report.values()))
        if import_module("src.evaluation." + cfg["benchmark"]).COMBINE_SPLITS
        else report
    )
    atomic_json_save(final, out / "mean.json")
    print(final, flush=True)
