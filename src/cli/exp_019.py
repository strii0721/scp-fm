"""Evaluate EXP_009's MLP decoder on the public Norman Additive splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from src.cli.preprocess import digest, exclusive
from src.cli.refine_train import fit
from src.data.norman import load_split, prepare
from src.data.norman_sampling import NormanPopulations, population_loss
from src.evaluation.norman import METRICS, evaluate
from src.nn.variant_019 import build
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.io import atomic_json_save


def _read(path):
    return json.loads(path.read_text())


def _load(cfg, split):
    root = Path(cfg["runtime"]["dataset_root"])
    return NormanPopulations(load_split(root, split, cfg["norman"]), cfg, split)


def _plan(pop, cfg, folder, signature):
    spec = cfg["train"]
    val = pop.plan(
        "valid", spec["validation_batches"], spec["batch_size"], spec["validation_seed"]
    )
    record = {
        "data": pop.data.fingerprint,
        "signature": signature,
        "split": pop.split,
        "fit": pop.fit,
        "validation": pop.valid,
        "inputs": {k: rows.tolist() for k, rows in pop.inputs.items()},
        "test_sizes": {k: len(rows) for k, rows in pop.data.test.items()},
        "eval_genes": pop.data.eval_genes.tolist(),
        "model_genes": pop.data.x.shape[1],
    }
    folder.mkdir(parents=True, exist_ok=True)
    plan_file = folder / "plan.json"
    if plan_file.exists():
        if _read(plan_file) != record:
            raise ValueError(f"Refusing to replace an existing plan in {folder}")
        np.testing.assert_array_equal(np.load(folder / "validation.npy"), val)
    else:
        np.save(folder / "validation.npy", val)
        atomic_json_save(record, plan_file)
    return digest(record)


def prepare_all(cfg, out, revision, archive=None):
    rt = cfg["runtime"]
    signature = digest([cfg, revision])
    stamp = out / "prepared.json"
    with exclusive(out / ".prepare.lock"):
        if stamp.exists() and _read(stamp)["signature"] != signature:
            raise ValueError("Configuration or revision differs from prior run")
        prepare(Path(archive or rt["archive"]), Path(rt["dataset_root"]), cfg["norman"])
        plans = {}
        for split in cfg["norman"]["splits"]:
            folder = out / f"split_{split}"
            plans[str(split)] = _plan(_load(cfg, split), cfg, folder, signature)
        result = {"signature": signature, "revision": revision, "plans": plans}
        if stamp.exists() and _read(stamp) != result:
            raise ValueError("The prepared inputs changed")
        save_effective_config(cfg, out / "config.yaml")
        atomic_json_save(result, stamp)


@torch.inference_mode()
def reconstruct(model, pop, cfg, seed, device):
    """The number of generated cells is set by the noise, never the input size."""
    model.eval()
    outputs = []
    for j, rows in enumerate(pop.inputs.values()):
        x = torch.from_numpy(pop.data.x[rows]).unsqueeze(0).to(device)
        rng = np.random.default_rng([cfg["evaluation"]["seed"], 1, pop.split, seed, j])
        noise = rng.standard_normal((1, cfg["cells"], x.shape[-1]), dtype=np.float32)
        pred = model(x, torch.from_numpy(noise).to(device))
        if pred.shape != noise.shape:
            raise ValueError("Wrong reconstruction shape")
        outputs.append(pred[0].cpu().numpy())
    return np.stack(outputs)


def score(pop, predictions, dest, threads):
    genes, x = pop.data.eval_genes, pop.data.x
    generated = {
        label: values[:, genes]
        for label, values in zip(pop.inputs, predictions, strict=True)
    }
    # Score against all observed cells, including those used as input.
    real = {k: x[np.ix_(v, genes)] for k, v in pop.data.test.items()}
    control = x[np.ix_(pop.data.train["control"], genes)]
    return evaluate(generated, real, control, dest, threads)


def _artifacts(dest):
    files = (
        "fit.json",
        "best.pt",
        "reconstructed.npy",
        "results.csv",
        "agg_results.csv",
    )
    return {name: checksum(dest / name) for name in files}


def run_seed(cfg, out, stamp, split, seed, device):
    folder = out / f"split_{split}"
    plan = _read(folder / "plan.json")
    if digest(plan) != stamp["plans"][str(split)]:
        raise ValueError("Modified sampling plan")
    identity = digest([stamp["plans"][str(split)], seed])
    dest = folder / "runs" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / "done.json"
    if done.exists():
        previous = _read(done)
        if previous["identity"] != identity:
            raise ValueError("Incompatible completed run")
        if previous["artifacts"] != _artifacts(dest):
            raise ValueError(f"Modified model or results in {dest}")
        return
    pop = _load(cfg, split)
    if _plan(pop, cfg, folder, stamp["signature"]) != stamp["plans"][str(split)]:
        raise ValueError("Different Norman inputs")
    torch.manual_seed(seed)
    model = build(cfg, pop.data.x.shape[1], device)
    if not (dest / "fit.json").exists():
        fit(
            model,
            pop,
            cfg,
            seed,
            dest,
            device,
            identity,
            loss_fn=population_loss,
            monitor=None,
        )
    trained = _read(dest / "fit.json")
    if trained["fingerprint"] != identity:
        raise ValueError("Incompatible fitted model")
    weights = dest / "best.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    predictions = reconstruct(model, pop, cfg, seed, device)
    np.save(dest / "reconstructed.npy", predictions)
    scores = score(pop, predictions, dest, cfg["evaluation"]["threads"])
    atomic_json_save(
        {
            "identity": identity,
            "split": split,
            "seed": seed,
            "best_epoch": trained["best_epoch"],
            "artifacts": _artifacts(dest),
            "scores": scores,
        },
        done,
    )
    print(f"split={split} seed={seed}", scores, flush=True)


def summarize(cfg, out, stamp):
    seeds = cfg["seeds"]
    splits = cfg["norman"]["splits"]
    rows, means = [], []
    for split in splits:
        folder = out / f"split_{split}"
        key = stamp["plans"][str(split)]
        if digest(_read(folder / "plan.json")) != key:
            raise ValueError("Sampling plan changed")
        values = []
        for seed in seeds:
            done = _read(folder / "runs" / f"seed_{seed}" / "done.json")
            if (done["split"], done["seed"], done["identity"]) != (
                split,
                seed,
                digest([key, seed]),
            ):
                raise ValueError("Wrong split, seed or configuration")
            scores = [done["scores"][k] for k in METRICS]
            if not np.isfinite(scores).all():
                raise ValueError("Incomplete cell-eval scores")
            rows.append([split, seed, *scores])
            values.append(scores)
        means.append(np.mean(values, axis=0))
        rows.append([split, "mean", *means[-1]])
    overall = np.mean(means, axis=0).tolist()
    rows.append(["mean", "mean", *overall])
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    table = summary / "scores.csv"
    with table.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "seed", *METRICS])
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)
    scores = dict(zip(METRICS, overall, strict=True))
    atomic_json_save(scores, summary / "mean.json")
    print("EXP_019 Pop-FM", scores, flush=True)
    return scores


def launch(config, cfg, log, cards):
    jobs = list(product(cfg["norman"]["splits"], cfg["seeds"]))

    def worker(card, assigned):
        for split, seed in assigned:
            path = log / f"split_{split}_seed_{seed}.log"
            print(f"split={split} seed={seed} GPU={card} log={path}", flush=True)
            with path.open("a") as handle:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "src.cli.exp_019",
                        "--config",
                        config,
                        "--stage",
                        "run",
                        "--gpus",
                        card,
                        "--split",
                        str(split),
                        "--seed",
                        str(seed),
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": card},
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

    # One process at a time per device, even for a single-GPU invocation.
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        workers = [
            pool.submit(worker, card, jobs[i :: len(cards)])
            for i, card in enumerate(cards)
        ]
        for w in workers:
            w.result()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--stage", choices=("all", "prepare", "run", "summary"), default="all"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", type=int)
    parser.add_argument("--archive", help="Local copy of the official Norman ZIP")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cards = args.gpus.split(",")
    if not all(c.isdecimal() for c in cards) or len(set(map(int, cards))) != len(cards):
        parser.error("Provide distinct GPU indices separated by commas")
    if args.stage == "run":
        if (
            len(cards) != 1
            or args.seed not in cfg["seeds"]
            or args.split not in cfg["norman"]["splits"]
        ):
            parser.error("run requires one GPU, a registered --split and --seed")
        os.environ["CUDA_VISIBLE_DEVICES"] = cards[0]
    elif args.split is not None or args.seed is not None:
        parser.error("Use --stage run to specify one split and seed")
    if args.archive and args.stage not in {"all", "prepare"}:
        parser.error("--archive is only used by the prepare and all stages")
    if (
        cfg["cells"] != 128
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
        or not cfg["seeds"]
    ):
        parser.error("Expected 128 output cells and distinct training seeds")
    _, out, log = resolve_exp_dirs(cfg)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if args.stage in {"all", "prepare"}:
        prepare_all(cfg, out, revision, args.archive)
    stamp = _read(out / "prepared.json")
    if stamp["signature"] != digest([cfg, revision]):
        raise ValueError("Configuration or revision changed after preparation")
    if args.stage == "run":
        with exclusive(out / f".split-{args.split}-seed-{args.seed}.lock"):
            run_seed(cfg, out, stamp, args.split, args.seed, torch.device("cuda:0"))
    if args.stage == "all":
        launch(args.config, cfg, log, cards)
    if args.stage in {"all", "summary"}:
        summarize(cfg, out, stamp)


if __name__ == "__main__":
    main()
