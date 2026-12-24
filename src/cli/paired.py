"""Score paired reconstruction runs without pooling different benchmark tasks."""

from __future__ import annotations

import csv
import zipfile

import numpy as np
import torch

from src.cli.preprocess import digest, exclusive
from src.cli.reconstruction import (
    _artifacts,
    _dataset,
    _fit_model,
    _load,
    _plan,
    _read,
    launch,
    reconstruct,
)
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def save_output(folder, values, labels):
    """Store all cells in an NPZ with the condition order used for decoding."""
    temp = folder / "reconstructed.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in (("expression", values), ("labels", np.asarray(labels))):
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)
    temp.replace(folder / "reconstructed.npz")


def _mean(records, groups, metrics):
    """Never silently discard a missing round or seed from a reported mean."""
    if not records:
        raise ValueError("Missing evaluation")
    for record in records:
        if set(record) != set(groups) or any(
            set(row) != set(metrics) for row in record.values()
        ):
            raise ValueError("Missing group or metric")
    out = {}
    for group in groups:
        out[group] = {}
        for name in metrics:
            values = [record[group][name] for record in records]
            if any(v is not None and not np.isfinite(v) for v in values):
                raise ValueError(f"Non-finite {group}/{name}")
            out[group][name] = None if None in values else float(np.mean(values))
    return out


def _identity(cfg, out, stamp, split):
    plan = _read(out / f"split_{split}" / "plan.json")
    key = stamp["plans"][str(split)]
    if digest(plan) != key:
        raise ValueError("Modified sampling plan")
    del plan["signature"]
    shared = digest([stamp["revision"], plan, cfg["evaluation"], cfg["cells"]])
    return key, shared, sorted(set(plan["groups"].values()))


def _run_dir(out, split, seed):
    if seed is None:
        return out.parent / "sampled" / f"split_{split}"
    return out / f"split_{split}" / "runs" / f"seed_{seed}"


def _evaluate(cfg, pop, evaluator, dest, identity, seed=None, model=None, device=None):
    meta = {"identity": identity, "split": pop.split, "seed": seed}
    if model is not None:
        meta.update(
            checkpoint=checksum(dest / "best.pt"),
            best_epoch=_read(dest / "fit.json")["best_epoch"],
        )
    for r in range(cfg["evaluation"]["rounds"]):
        folder = dest / f"round_{r:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "done.json"
        key = digest([meta, r])
        if marker.exists():
            saved = _read(marker)
            if saved["identity"] != key or saved["artifacts"] != _artifacts(
                folder, model is not None
            ):
                raise ValueError(f"Different or modified round at {folder}")
            continue
        predictions = None
        if model is not None:
            predictions = reconstruct(model, pop, cfg, seed, device, r)
            save_output(folder, predictions, list(pop.inputs[r]))
        scores = evaluator.evaluate(pop, predictions, folder, r)
        del predictions
        _mean([scores], sorted(set(pop.data.groups.values())), evaluator.METRICS)
        result = {
            "round": r,
            "identity": key,
            "scores": scores,
            "artifacts": _artifacts(folder, model is not None),
        }
        atomic_json_save(result, marker)
        print(f"split={pop.split} seed={seed} round={r} {scores}", flush=True)
    atomic_json_save(meta, dest / "done.json")


def summarize(cfg, out, stamp, metrics):
    rows = []
    result = {"sampled": {}, "pop": {}}

    def add(group, arm, split, seed, r, values):
        rows.append([group, arm, split, seed, r, *(values[k] for k in metrics)])

    for split in _dataset(cfg)["splits"]:
        plan_id, shared_id, groups = _identity(cfg, out, stamp, split)
        models = []
        if set(groups).intersection(result["pop"]):
            raise ValueError("Group identifiers must be unique across tasks")
        for seed in [None, *cfg["seeds"]]:
            arm = "sampled" if seed is None else "pop"
            dest = _run_dir(out, split, seed)
            meta = _read(dest / "done.json")
            key = shared_id if seed is None else digest([plan_id, seed])
            if (meta["identity"], meta["seed"], meta["split"]) != (key, seed, split):
                raise ValueError("Wrong run identity")
            if seed is not None and checksum(dest / "best.pt") != meta["checkpoint"]:
                raise ValueError("Modified checkpoint")
            draws = []
            for r in range(cfg["evaluation"]["rounds"]):
                folder = dest / f"round_{r:02d}"
                rec = _read(folder / "done.json")
                if (
                    rec["round"] != r
                    or rec["identity"] != digest([meta, r])
                    or any(
                        checksum(folder / f) != rec["artifacts"][f]
                        for f in ("agg_results.csv", "results.csv", "coverage.json")
                    )
                ):
                    raise ValueError(f"Invalid evaluation at {folder}")
                draws.append(rec["scores"])
                for g in groups:
                    add(g, arm, split, seed, r, draws[-1][g])
            means = _mean(draws, groups, metrics)
            if seed is None:
                result["sampled"].update(means)
            else:
                models.append(means)
            for g in groups:
                add(g, arm, split, seed, "mean", means[g])
        mean = _mean(models, groups, metrics)
        result["pop"].update(mean)
        for g in groups:
            add(g, "pop", split, "mean", "mean", mean[g])
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    with (summary / "scores.tmp").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "arm", "split", "seed", "round", *metrics])
        writer.writerows(rows)
    (summary / "scores.tmp").replace(summary / "scores.csv")
    atomic_json_save(result, summary / "mean.json")
    print(cfg["runtime"]["exp_name"], result, flush=True)
    return result


def execute(args, cfg, out, stamp, log, cards, dataset, evaluator, module):
    if args.stage in {"reference", "run", "train", "all"}:
        splits = [args.split] if args.split is not None else _dataset(cfg)["splits"]
        for split in splits:
            key, shared_id, _ = _identity(cfg, out, stamp, split)
            pop = _load(cfg, split, dataset)
            if _plan(pop, cfg, out / f"split_{split}", stamp["signature"]) != key:
                raise ValueError("Different reconstruction inputs")
            dest = _run_dir(out, split, args.seed)
            with exclusive(dest / ".worker.lock"):
                if args.seed is None:
                    _evaluate(cfg, pop, evaluator, dest, shared_id)
                else:
                    device = torch.device("cuda:0")
                    identity = digest([key, args.seed])
                    model, _ = _fit_model(cfg, pop, dest, identity, args.seed, device)
                    if args.stage == "run":
                        _evaluate(
                            cfg,
                            pop,
                            evaluator,
                            dest,
                            identity,
                            args.seed,
                            model,
                            device,
                        )
            del pop
    if args.stage == "all":
        launch(args.config, cfg, log, cards, module)
    if args.stage in {"all", "summary"}:
        summarize(cfg, out, stamp, evaluator.METRICS)
