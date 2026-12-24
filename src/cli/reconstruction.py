"""Train population autoencoders and score held-out, condition-level reconstructions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import numpy as np
import torch

from src.cli.preprocess import digest, exclusive
from src.cli.refine_train import fit
from src.data import norman_biolord, perturbnet
from src.data.norman import load_split, prepare
from src.data.norman_sampling import NormanPopulations, population_loss
from src.data.population_batches import PopulationBatches
from src.evaluation import biolord, cellflow
from src.evaluation import perturbnet as perturbnet_scores
from src.evaluation.norman import METRICS, evaluate
from src.nn.variant_019 import build
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.io import atomic_json_save

H5AD = {"cellflow": norman_biolord, "biolord": norman_biolord, "perturbnet": perturbnet}


def _read(path):
    return json.loads(path.read_text())


def _dataset(cfg):
    return cfg[cfg.get("benchmark", "norman")]


def _metrics(cfg):
    return {
        "cellflow": cellflow.METRICS,
        "perturbnet": perturbnet_scores.METRICS,
        "biolord": biolord.METRICS,
        "norman": METRICS,
    }[cfg.get("benchmark", "norman")]


def _load(cfg, split):
    root = Path(cfg["runtime"]["dataset_root"])
    if cfg.get("benchmark") in H5AD:
        data = H5AD[cfg["benchmark"]].load_split(root, split, _dataset(cfg))
        return PopulationBatches(data, cfg, split, data.train, data.valid)
    return NormanPopulations(load_split(root, split, cfg["norman"]), cfg, split)


def _plan(pop, cfg, folder, signature):
    spec = cfg["train"]
    val = pop.plan(
        "valid",
        spec["validation_batches"],
        spec.get("validation_batch_size", spec["batch_size"]),
        spec["validation_seed"],
    )
    record = {
        "data": pop.data.fingerprint,
        "signature": signature,
        "split": pop.split,
        "fit": pop.fit,
        "validation": pop.valid,
        "inputs": [
            {k: rows.tolist() for k, rows in draw.items()} for draw in pop.inputs
        ],
        "test_sizes": {k: len(rows) for k, rows in pop.data.test.items()},
        "eval_genes": pop.data.eval_genes.tolist(),
        "model_genes": pop.data.x.shape[1],
    }
    if cfg.get("benchmark") in ("cellflow", "biolord"):
        record["test_order"] = sorted(pop.data.test)
        record["groups"] = pop.data.groups
    if cfg.get("benchmark") == "perturbnet":
        # Store the exact capped reference populations, including their original row IDs.
        record["test_order"] = sorted(pop.data.test)
        source = Path(cfg["evaluation"]["table4_list"])
        if checksum(source) != cfg["evaluation"]["table4_sha256"]:
            raise ValueError("PerturbNet Table 4 condition list changed")
        included = sorted(pop.data.table4)
        if included != _read(source)[str(pop.split)]:
            raise ValueError("PerturbNet subgroup differs from the authors' Table 4")
        record["table4"] = included
        record["reference_rows"] = {key: v.tolist() for key, v in pop.data.test.items()}
    if cfg.get("benchmark") == "biolord":
        record["no_perturb_mse"] = cfg["evaluation"]["no_perturb_mse"][pop.split]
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
        h5ad = cfg.get("benchmark") in H5AD
        prepare_fn = H5AD[cfg["benchmark"]].prepare if h5ad else prepare
        root = Path(rt["dataset_root"])
        with exclusive(root / ".prepare.lock") if h5ad else nullcontext():
            prepare_fn(Path(archive or rt["archive"]), root, _dataset(cfg))
        plans = {}
        for split in _dataset(cfg)["splits"]:
            folder = out / f"split_{split}"
            plans[str(split)] = _plan(_load(cfg, split), cfg, folder, signature)
        result = {"signature": signature, "revision": revision, "plans": plans}
        if stamp.exists() and _read(stamp) != result:
            raise ValueError("The prepared inputs changed")
        save_effective_config(cfg, out / "config.yaml")
        atomic_json_save(result, stamp)


@torch.inference_mode()
def reconstruct(model, pop, cfg, seed, device, round_id):
    """The number of generated cells is set by the noise, never the input size."""
    model.eval()
    outputs = []
    for j, rows in enumerate(pop.inputs[round_id].values()):
        x = torch.from_numpy(pop.data.x[rows]).unsqueeze(0).to(device)
        rng = np.random.default_rng(
            [cfg["evaluation"]["seed"], 1, pop.split, seed, round_id, j]
        )
        noise = rng.standard_normal((1, cfg["cells"], x.shape[-1]), dtype=np.float32)
        pred = model(x, torch.from_numpy(noise).to(device))
        if pred.shape != noise.shape:
            raise ValueError("Wrong reconstruction shape")
        outputs.append(pred[0].cpu().numpy())
    return np.stack(outputs)


def score(pop, predictions, dest, threads, round_id):
    """Compare X or its reconstruction with Z on the same ordered genes."""
    genes, x = pop.data.eval_genes, pop.data.x
    draw = pop.inputs[round_id]
    if predictions is None:
        candidate = {label: x[np.ix_(rows, genes)] for label, rows in draw.items()}
    else:
        if predictions.shape != (len(draw), pop.cells, x.shape[1]):
            raise ValueError("Invalid generated populations")
        candidate = {
            label: values[:, genes]
            for label, values in zip(draw, predictions, strict=True)
        }
    real = {k: x[np.ix_(v, genes)] for k, v in pop.data.test.items()}
    control = x[np.ix_(pop.data.train["control"], genes)]
    return evaluate(candidate, real, control, dest, threads)


def _average(results, metrics=METRICS):
    # Within each round DE is averaged over conditions with defined ranks.
    # Do not silently drop an entire round, seed or split from a higher mean.
    if not results:
        raise ValueError("No evaluation results")
    scores = {}
    for metric in metrics:
        values = [row[metric] for row in results]
        if metric == "de_spearman_lfc_sig" and None in values:
            scores[metric] = None
        elif None in values or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores for {metric}")
        else:
            scores[metric] = float(np.mean(values))
    return scores


def _artifacts(dest, generated):
    files = ["results.csv", "agg_results.csv", "coverage.json"]
    if generated:
        files.append("reconstructed.npz")
    return {name: checksum(dest / name) for name in files}


def evaluate_rounds(pop, cfg, dest, identity, seed=None, model=None, device=None):
    generated = model is not None
    if generated != (seed is not None):
        raise ValueError("A reconstruction requires both model and seed")
    rounds = []
    for r in range(cfg["evaluation"]["rounds"]):
        folder = dest / f"round_{r:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "done.json"
        key = digest([identity, r])
        if marker.exists():
            record = _read(marker)
            if record["identity"] != key or record["artifacts"] != _artifacts(
                folder, generated
            ):
                raise ValueError(f"Incompatible or modified evaluation in {folder}")
        else:
            pred = None
            if generated:
                pred = reconstruct(model, pop, cfg, seed, device, r)
                np.savez_compressed(
                    folder / "reconstructed.npz",
                    expression=pred,
                    labels=list(pop.inputs[r]),
                )
            if cfg.get("benchmark") == "cellflow":
                scores = cellflow.evaluate(pop, pred, folder, r)
            elif cfg.get("benchmark") == "perturbnet":
                scores = perturbnet_scores.evaluate(pop, pred, folder, r)
            elif cfg.get("benchmark") == "biolord":
                denom = cfg["evaluation"]["no_perturb_mse"][pop.split]
                scores = biolord.evaluate(pop, pred, folder, denom, r)
            else:
                scores = score(pop, pred, folder, cfg["evaluation"]["threads"], r)
            record = {
                "identity": key,
                "round": r,
                "scores": scores,
                "valid_de": _read(folder / "coverage.json")["valid"],
                "artifacts": _artifacts(folder, generated),
            }
            atomic_json_save(record, marker)
            print(f"split={pop.split} seed={seed} round={r} {scores}", flush=True)
        rounds.append(record)
    return {
        "identity": identity,
        "split": pop.split,
        "seed": seed,
        "rounds": rounds,
        "scores": _average([row["scores"] for row in rounds], _metrics(cfg)),
    }


def run_seed(cfg, out, stamp, split, seed, device):
    folder = out / f"split_{split}"
    key = stamp["plans"][str(split)]
    if digest(_read(folder / "plan.json")) != key:
        raise ValueError("Modified sampling plan")
    pop = _load(cfg, split)
    if _plan(pop, cfg, folder, stamp["signature"]) != key:
        raise ValueError("Different reconstruction inputs")
    # X and Z are shared. Only the first worker of a split evaluates X.
    if seed == cfg["seeds"][0]:
        reference = folder / "sampled"
        result = evaluate_rounds(pop, cfg, reference, digest([key, None]))
        atomic_json_save(result, reference / "done.json")

    identity = digest([key, seed])
    dest = folder / "runs" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    done = dest / "done.json"
    weights = dest / "best.pt"
    if done.exists():
        prior = _read(done)
        if prior["identity"] != identity or prior["checkpoint"] != checksum(weights):
            raise ValueError(f"Modified model in {dest}")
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
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    result = evaluate_rounds(pop, cfg, dest, identity, seed, model, device)
    result.update(best_epoch=trained["best_epoch"], checkpoint=checksum(weights))
    atomic_json_save(result, done)


def _summary_rows(cfg, out, stamp):
    """Average rounds within models, then seeds within splits, then splits."""
    for split in _dataset(cfg)["splits"]:
        folder = out / f"split_{split}"
        key = stamp["plans"][str(split)]
        if digest(_read(folder / "plan.json")) != key:
            raise ValueError("Sampling plan changed")
        for seed in [None, *cfg["seeds"]]:
            path = (
                folder / "sampled" if seed is None else folder / "runs" / f"seed_{seed}"
            )
            done = _read(path / "done.json")
            identity = digest([key, seed])
            if (done["split"], done["seed"], done["identity"]) != (
                split,
                seed,
                identity,
            ):
                raise ValueError("Wrong split, seed or configuration")
            rounds = done["rounds"]
            if len(rounds) != cfg["evaluation"]["rounds"]:
                raise ValueError("Incomplete evaluation rounds")
            for r, record in enumerate(rounds):
                if record["round"] != r or record["identity"] != digest([identity, r]):
                    raise ValueError("Unexpected evaluation round")
            if cfg.get("benchmark") in H5AD:
                for record in rounds:
                    round_dir = path / f"round_{record['round']:02d}"
                    if (
                        checksum(round_dir / "results.csv")
                        != record["artifacts"]["results.csv"]
                    ):
                        raise ValueError(f"Invalid per-condition scores in {round_dir}")
            scores = _average([row["scores"] for row in rounds], _metrics(cfg))
            if scores != done["scores"]:
                raise ValueError("Invalid round average")
            yield split, seed, scores, rounds


def _pooled_summary(cfg, out, rows, **options):
    """Pool condition/split pairs per category before averaging over draws and seeds."""
    evaluator = {"cellflow": cellflow, "perturbnet": perturbnet_scores}[
        cfg["benchmark"]
    ]
    splits = _dataset(cfg)["splits"]
    metrics = _metrics(cfg)
    results = {}
    for label, seeds in (("sampled", [None]), ("pop", cfg["seeds"])):
        seed_scores = []
        for seed in seeds:
            name = "sampled" if seed is None else f"runs/seed_{seed}"
            draw_scores = []
            for r in range(cfg["evaluation"]["rounds"]):
                tables = [
                    out / f"split_{s}" / name / f"round_{r:02d}" / "results.csv"
                    for s in splits
                ]
                scores = evaluator.pooled_scores(tables, **options)
                draw_scores.append(scores)
                rows.append(
                    [label, "pooled", seed, r, "", *(scores[k] for k in metrics)]
                )
            score = _average(draw_scores, metrics)
            seed_scores.append(score)
            rows.append([label, "pooled", seed, "mean", "", *score.values()])
        results[label] = _average(seed_scores, metrics)
        rows.append([label, "pooled", "mean", "mean", "", *results[label].values()])
    return results


def summarize(cfg, out, stamp):
    metrics = _metrics(cfg)
    groups = {"sampled": {}, "pop": {}}
    rows = []
    for split, seed, scores, rounds in _summary_rows(cfg, out, stamp):
        label = "sampled" if seed is None else "pop"
        groups[label].setdefault(split, []).append(scores)
        for record in rounds:
            rows.append(
                [
                    label,
                    split,
                    seed,
                    record["round"],
                    record["valid_de"],
                    *(record["scores"][k] for k in metrics),
                ]
            )
        rows.append([label, split, seed, "mean", "", *scores.values()])
    if cfg.get("benchmark") in ("cellflow", "perturbnet"):
        results = _pooled_summary(cfg, out, rows)
    else:
        results = {}
        for label, per_split in groups.items():
            means = []
            for split, values in per_split.items():
                mean = _average(values, metrics)
                means.append(mean)
                rows.append([label, split, "mean", "mean", "", *mean.values()])
            results[label] = _average(means, metrics)
            rows.append([label, "mean", "mean", "mean", "", *results[label].values()])
    summary = out / "summary"
    summary.mkdir(exist_ok=True)
    if cfg.get("benchmark") == "perturbnet":
        # The full set is retained separately. Only the published subset is
        # comparable to the authors' aggregation over 284 condition/split pairs.
        full = _pooled_summary(cfg, out, [], table4_only=False)
        atomic_json_save(full, summary / "all_conditions.json")
    table = summary / "scores.csv"
    with table.with_suffix(".tmp").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "split", "seed", "round", "valid_de", *metrics])
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)
    atomic_json_save(results, summary / "mean.json")
    print(cfg["runtime"]["exp_name"], results, flush=True)
    return results


def launch(config, cfg, log, cards):
    jobs = list(product(_dataset(cfg)["splits"], cfg["seeds"]))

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
                        "src.cli.reconstruction",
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


def main(expected=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--stage", choices=("all", "prepare", "run", "summary"), default="all"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", type=int)
    parser.add_argument("--archive", help="Local copy of the source dataset")
    args = parser.parse_args()
    cfg = load_config(args.config)
    benchmark = cfg.get("benchmark", "norman")
    if benchmark not in ("norman", *H5AD) or (expected and benchmark != expected):
        parser.error("The selected benchmark does not match this entry point")
    if benchmark in H5AD and _dataset(cfg)["protocol"] != benchmark:
        parser.error("The dataset protocol differs from the benchmark")
    if benchmark == "biolord":
        references = cfg["evaluation"]["no_perturb_mse"]
        if set(references) != set(_dataset(cfg)["splits"]) or not all(
            set(group) == {"D0", "D1", "D2"}
            and all(np.isfinite(v) and v > 0 for v in group.values())
            for group in references.values()
        ):
            parser.error(
                "Missing or invalid per-split, per-category no-perturbation MSE"
            )
    cards = args.gpus.split(",")
    if not all(c.isdecimal() for c in cards) or len(set(map(int, cards))) != len(cards):
        parser.error("Provide distinct GPU indices separated by commas")
    if args.stage == "run":
        if (
            len(cards) != 1
            or args.seed not in cfg["seeds"]
            or args.split not in _dataset(cfg)["splits"]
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
